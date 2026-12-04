"""Face recognition engine.

Backbones (env FACE_BACKBONE):
  auto     (default) arcface if an arcface_model.pt is present, otherwise facenet
  arcface  MTCNN 5-point alignment (112x112) -> trained IResNet (ArcFace/AdaFace) -> cosine distance
  facenet  MTCNN 160x160 crop -> pretrained FaceNet (VGGFace2)
  custom   legacy ResNet-18 face_model.pt (embeddings collapsed; kept only for comparison)

Embeddings from different backbones are NOT comparable: after switching, run
`python backend/reembed.py` once so every stored case/sighting is re-embedded.
"""
import os
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torchvision import transforms
from torchvision.models import resnet18
from facenet_pytorch import InceptionResnetV1, MTCNN

HERE = os.path.dirname(os.path.abspath(__file__))
MODEL_CANDIDATES = [
    os.path.join(HERE, "face_model.pt"),
    os.path.join(HERE, "..", "face_model.pt"),
]
DEFAULT_FACENET_THRESHOLD = 0.38
DEFAULT_CUSTOM_THRESHOLD = 0.055
DEFAULT_ARCFACE_THRESHOLD = 0.70  # cosine distance; overridden by the threshold stored in the checkpoint

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class NoFaceError(Exception):
    pass


class FaceEmbedder(nn.Module):
    """ResNet-18 backbone + linear/BatchNorm projection head producing L2-normalized embeddings."""

    def __init__(self, emb_dim: int = 512):
        super().__init__()
        self.backbone = resnet18(weights=None)
        self.backbone.fc = nn.Identity()
        self.head = nn.Sequential(
            nn.Dropout(0.2),
            nn.Linear(512, emb_dim),
            nn.BatchNorm1d(emb_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.head(self.backbone(x)), dim=1)


def _resolve_model_path() -> str | None:
    for path in MODEL_CANDIDATES:
        if os.path.isfile(path):
            return os.path.abspath(path)
    return None


def _resolve_arcface_path() -> str | None:
    candidates = [
        os.environ.get("FACE_MODEL_PATH", ""),
        os.path.join(HERE, "arcface_model.pt"),
        os.path.join(HERE, "..", "arcface_model.pt"),
    ]
    for path in candidates:
        if path and os.path.isfile(path):
            return os.path.abspath(path)
    return None


def _extract_state_and_threshold(ckpt):
    if isinstance(ckpt, dict) and any(k in ckpt for k in ("model", "state_dict", "model_state_dict")):
        state = ckpt.get("model") or ckpt.get("state_dict") or ckpt.get("model_state_dict")
        threshold = ckpt.get("threshold")
        return state, float(threshold) if threshold is not None else None
    return ckpt, None


class FaceEngine:
    def __init__(self):
        try:
            torch.set_num_threads(1)
        except Exception:
            pass
        self.device = "cuda" if torch.cuda.is_available() else "cpu"
        self._is_resnet_embedder = False
        self._is_arcface = False
        self._norm = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)

        backbone_choice = os.environ.get("FACE_BACKBONE", "auto").strip().lower()
        custom_threshold_env = os.environ.get("FACE_THRESHOLD")
        arcface_path = _resolve_arcface_path()
        if backbone_choice == "auto":
            backbone_choice = "arcface" if arcface_path else "facenet"
        if backbone_choice == "arcface" and not arcface_path:
            print("[face] FACE_BACKBONE=arcface but no arcface_model.pt found, falling back to FaceNet")
            backbone_choice = "facenet"
        self.backbone_name = backbone_choice

        if backbone_choice == "arcface":
            from iresnet import build_iresnet
            from face_align import FaceAligner

            ckpt = torch.load(arcface_path, map_location="cpu", weights_only=False, mmap=True)  # lower peak RAM
            state = ckpt["model"] if isinstance(ckpt, dict) and "model" in ckpt else ckpt
            state = {k: (v.float() if v.is_floating_point() else v) for k, v in state.items()}
            arch = ckpt.get("arch", "r50") if isinstance(ckpt, dict) else "r50"
            self.model = build_iresnet(arch).to(self.device)
            self.model.load_state_dict(state, strict=True)
            if custom_threshold_env is not None:
                self.threshold = float(custom_threshold_env)
            elif isinstance(ckpt, dict) and ckpt.get("threshold") is not None:
                self.threshold = float(ckpt["threshold"])
            else:
                self.threshold = DEFAULT_ARCFACE_THRESHOLD
            self.aligner = FaceAligner(device=self.device)
            self.mtcnn = self.aligner.mtcnn
            self._is_arcface = True
            del ckpt, state
            print(f"[face] loaded ArcFace IResNet-{arch[1:]} from {arcface_path}, threshold={self.threshold:.3f}")
        elif backbone_choice == "custom":
            model_path = _resolve_model_path()
            if model_path:
                try:
                    ckpt = torch.load(model_path, map_location=self.device, weights_only=True)
                except Exception:
                    ckpt = torch.load(model_path, map_location=self.device, weights_only=False)

                state, ckpt_threshold = _extract_state_and_threshold(ckpt)
                if custom_threshold_env is not None:
                    self.threshold = float(custom_threshold_env)
                elif ckpt_threshold is not None:
                    self.threshold = ckpt_threshold
                else:
                    self.threshold = DEFAULT_CUSTOM_THRESHOLD

                if isinstance(state, dict) and any(k.startswith("backbone.") for k in state):
                    emb_dim = int(state["head.1.weight"].shape[0]) if "head.1.weight" in state else 512
                    self.model = FaceEmbedder(emb_dim=emb_dim).to(self.device)
                    self.model.load_state_dict(state, strict=True)
                    self._is_resnet_embedder = True
                    self.mtcnn = MTCNN(image_size=160, margin=20, post_process=False, device=self.device)
                    print(f"[face] loaded custom ResNet18 model from {model_path}, threshold={self.threshold:.3f}")
                else:
                    self.model = InceptionResnetV1(pretrained="vggface2").to(self.device)
                    self.model.load_state_dict(state)
                    self.mtcnn = MTCNN(image_size=160, margin=20, device=self.device)
                    print(f"[face] loaded custom FaceNet model from {model_path}, threshold={self.threshold:.3f}")
            else:
                self.threshold = float(custom_threshold_env) if custom_threshold_env else DEFAULT_FACENET_THRESHOLD
                self.model = InceptionResnetV1(pretrained="vggface2").to(self.device)
                self.mtcnn = MTCNN(image_size=160, margin=20, device=self.device)
                print(f"[face] custom model not found, falling back to FaceNet (VGGFace2), threshold={self.threshold:.3f}")
        else:
            # Default production backbone: FaceNet (VGGFace2) with verified face/gender separation
            self.threshold = float(custom_threshold_env) if custom_threshold_env else DEFAULT_FACENET_THRESHOLD
            self.model = InceptionResnetV1(pretrained="vggface2").to(self.device)
            self.mtcnn = MTCNN(image_size=160, margin=20, device=self.device)
            print(f"[face] loaded pre-trained FaceNet (VGGFace2), threshold={self.threshold:.3f}")

        self.model.eval()

    def embed(self, image_path: str) -> np.ndarray:
        if self._is_arcface:
            return self._embed_arcface(image_path)
        from face_align import load_rgb

        with Image.open(image_path) as img:
            rgb_img = load_rgb(img)  # applies phone EXIF rotation before detection
        face = self.mtcnn(rgb_img)
        if face is None:
            raise NoFaceError("No face detected in the photo")
        if self._is_resnet_embedder:
            face = self._norm(face / 255.0)
        else:
            if face.max() > 1.0:
                face = (face - 127.5) / 128.0
        with torch.no_grad():
            e = self.model(face.unsqueeze(0).to(self.device))
            e = F.normalize(e, dim=1)
        del face
        return e[0].cpu().numpy().astype("float32")

    def _embed_arcface(self, image_path: str) -> np.ndarray:
        face = self.aligner.align(image_path)
        if face is None:
            raise NoFaceError("No face detected in the photo")
        x = torch.from_numpy(np.ascontiguousarray(face)).permute(2, 0, 1).float()
        x = ((x / 255.0 - 0.5) / 0.5).unsqueeze(0).to(self.device)
        with torch.no_grad():
            x = torch.cat([x, torch.flip(x, dims=[3])])  # original + mirror, summed
            e = self.model(x).sum(0, keepdim=True)
            e = F.normalize(e, dim=1)
        return e[0].cpu().numpy().astype("float32")

    def distance(self, a: np.ndarray, b: np.ndarray) -> float:
        return float(1.0 - np.dot(a, b))

    def score(self, dist: float) -> int:
        """Convert distance to a 0-100 'match confidence' for display."""
        return int(round(max(0.0, min(1.0, 1 - dist / (2 * self.threshold))) * 100))
