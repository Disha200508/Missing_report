"""Run age-progression inference using pretrained HRFAE or trained RAGAN, IPCGAN, and StyleGAN2-ADA models."""

from __future__ import annotations

import argparse
import importlib.util
import sys
from functools import lru_cache
from pathlib import Path
from typing import Callable, Dict, List, Tuple

import cv2
import numpy as np
import torch
from PIL import Image

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from common.utkface_dataset import DEFAULT_AGE_BINS, age_to_group, build_transform, load_manifest
from common.utils import resolve_device, save_sample_grid, set_seed
from models.ipcgan.model import IPCGANGenerator
from models.ragan.model import RAGANGenerator
from models.stylegan2_ada.model import StyleGAN2Generator

TRAINED_MODELS = ("ragan", "ipcgan", "stylegan2_ada")
ALL_MODELS = ("hrfae", *TRAINED_MODELS)
HRFAE_DIR = PROJECT_ROOT / "external" / "HRFAE"
HRFAE_DEFAULT_CKPT = HRFAE_DIR / "logs" / "001" / "checkpoint"
HRFAE_MEAN = np.array([0.48501961, 0.45795686, 0.40760392], dtype=np.float32)
HRFAE_DEFAULT_AGES = (25, 35, 45, 55, 65)


def _load_module_from_path(module_name: str, file_path: Path):
    spec = importlib.util.spec_from_file_location(module_name, str(file_path))
    if spec is None or spec.loader is None:
        raise ImportError(f"Could not load module '{module_name}' from {file_path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def find_latest_checkpoint(model_name: str) -> Path:
    """Return the checkpoint path for `model_name`."""
    if model_name == "hrfae":
        if not HRFAE_DEFAULT_CKPT.exists():
            raise FileNotFoundError(
                f"HRFAE pretrained checkpoint not found at {HRFAE_DEFAULT_CKPT}. "
                "Download it via `external/HRFAE/logs/001/download.sh`."
            )
        return HRFAE_DEFAULT_CKPT

    ckpt_dir = PROJECT_ROOT / "outputs" / model_name / "checkpoints"
    candidates = sorted(ckpt_dir.glob("*.pt")) if ckpt_dir.exists() else []
    if not candidates:
        raise FileNotFoundError(
            f"No checkpoint found for '{model_name}' in {ckpt_dir}. Train the model first."
        )
    return candidates[-1]


@lru_cache(maxsize=1)
def _get_cascades() -> Tuple[cv2.CascadeClassifier, cv2.CascadeClassifier]:
    base = Path(cv2.data.haarcascades)
    fc = cv2.CascadeClassifier(str(base / "haarcascade_frontalface_default.xml"))
    ec = cv2.CascadeClassifier(str(base / "haarcascade_eye.xml"))
    return fc, ec


def detect_face_and_eyes(rgb_img: np.ndarray) -> Tuple[Tuple[int, int, int, int], np.ndarray, np.ndarray]:
    """Detect the largest frontal face box and left/right eye centers (Haar cascades)."""
    ih, iw = rgb_img.shape[:2]
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
    fc, ec = _get_cascades()

    faces = fc.detectMultiScale(gray, scaleFactor=1.1, minNeighbors=6, minSize=(60, 60))
    if len(faces) == 0:
        side = min(ih, iw)
        fx, fy = (iw - side) // 2, (ih - side) // 2
        fw, fh = side, side
    else:
        fx, fy, fw, fh = [int(v) for v in max(faces, key=lambda b: int(b[2]) * int(b[3]))]

    roi_gray = gray[fy : fy + int(fh * 0.6), fx : fx + fw]
    eyes = ec.detectMultiScale(roi_gray, scaleFactor=1.05, minNeighbors=5, minSize=(int(fw * 0.12), int(fw * 0.12)))
    eye_centers = [(fx + ex + ew / 2.0, fy + ey + eh / 2.0) for (ex, ey, ew, eh) in eyes]
    eye_centers.sort(key=lambda pt: pt[0])

    # Pick the widest pair that is roughly level (rejects nostril/eyebrow false positives).
    best = None
    for i in range(len(eye_centers)):
        for j in range(i + 1, len(eye_centers)):
            a, b = eye_centers[i], eye_centers[j]
            dx, dy = b[0] - a[0], abs(b[1] - a[1])
            if dx >= 0.22 * fw and dy <= 0.15 * fw and (best is None or dx > best[0]):
                best = (dx, a, b)

    if best is not None:
        left_eye = np.array(best[1], dtype=np.float32)
        right_eye = np.array(best[2], dtype=np.float32)
    else:
        left_eye = np.array([fx + fw * 0.32, fy + fh * 0.38], dtype=np.float32)
        right_eye = np.array([fx + fw * 0.68, fy + fh * 0.38], dtype=np.float32)

    return (fx, fy, fw, fh), left_eye, right_eye


_MP_MESH = None  # None = not tried yet, False = unavailable


def _mediapipe_eyes(rgb_img: np.ndarray) -> Tuple[np.ndarray, np.ndarray] | None:
    """Optional: iris centers from MediaPipe FaceMesh (far more stable than Haar eyes). Returns None if unavailable."""
    global _MP_MESH
    if _MP_MESH is False:
        return None
    try:
        if _MP_MESH is None:
            # Skip importing mediapipe when protobuf >= 5 removed MessageFactory.GetPrototype
            from google.protobuf.message_factory import MessageFactory

            if not hasattr(MessageFactory, "GetPrototype"):
                _MP_MESH = False
                return None

            import mediapipe as mp  # type: ignore

            _MP_MESH = mp.solutions.face_mesh.FaceMesh(
                static_image_mode=True, max_num_faces=1, refine_landmarks=True
            )
        res = _MP_MESH.process(np.ascontiguousarray(rgb_img))
    except Exception:
        _MP_MESH = False
        return None
    if not res.multi_face_landmarks:
        return None
    lm = res.multi_face_landmarks[0].landmark
    h, w = rgb_img.shape[:2]
    pts = sorted([(lm[468].x * w, lm[468].y * h), (lm[473].x * w, lm[473].y * h)])
    left = np.array(pts[0], dtype=np.float32)
    right = np.array(pts[1], dtype=np.float32)
    if right[0] - left[0] < 8:
        return None
    return left, right


def _similarity_from_eyes(
    src_l: np.ndarray, src_r: np.ndarray, dst_l: np.ndarray, dst_r: np.ndarray
) -> np.ndarray:
    """Exact 2x3 similarity transform (scale + rotation + translation) mapping the two src eyes onto the two dst eyes."""
    sv = src_r - src_l
    dv = dst_r - dst_l
    scale = float(np.linalg.norm(dv) / max(float(np.linalg.norm(sv)), 1e-6))
    ang = float(np.arctan2(dv[1], dv[0]) - np.arctan2(sv[1], sv[0]))
    c, s = scale * np.cos(ang), scale * np.sin(ang)
    rot = np.array([[c, -s], [s, c]], dtype=np.float64)
    t = dst_l.astype(np.float64) - rot @ src_l.astype(np.float64)
    return np.array([[c, -s, t[0]], [s, c, t[1]]], dtype=np.float64)


def align_face_ffhq(
    rgb_img: np.ndarray,
    output_size: int = 1024,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Warp the face into canonical FFHQ eye coordinates using reflect padding and return inverse transform."""
    eyes = _mediapipe_eyes(rgb_img)
    if eyes is None:
        _, left_eye, right_eye = detect_face_and_eyes(rgb_img)
    else:
        left_eye, right_eye = eyes

    dst_left = np.array([0.345 * output_size, 0.45 * output_size], dtype=np.float32)
    dst_right = np.array([0.655 * output_size, 0.45 * output_size], dtype=np.float32)

    M = _similarity_from_eyes(left_eye, right_eye, dst_left, dst_right)
    M_inv = cv2.invertAffineTransform(M)
    aligned = cv2.warpAffine(
        rgb_img,
        M,
        (output_size, output_size),
        flags=cv2.INTER_CUBIC,
        borderMode=cv2.BORDER_REFLECT_101,
    )
    return aligned, M_inv, dst_left, dst_right


def detect_and_crop_face(
    pil_img: Image.Image,
    margin_ratio: float = 0.16,
    y_shift_ratio: float = -0.03,
) -> Image.Image:
    """Detect the largest frontal face and crop a square portrait for UTKFace models."""
    rgb = np.array(pil_img.convert("RGB"))
    (fx, fy, fw, fh), _, _ = detect_face_and_eyes(rgb)
    cx = fx + fw / 2.0
    cy = fy + fh / 2.0 + fh * y_shift_ratio
    side = max(fw, fh) * (1.0 + 2.0 * margin_ratio)

    img_h, img_w = rgb.shape[:2]
    half = side / 2.0
    x1 = max(0, int(round(cx - half)))
    y1 = max(0, int(round(cy - half)))
    x2 = min(img_w, int(round(cx + half)))
    y2 = min(img_h, int(round(cy + half)))

    crop_side = min(x2 - x1, y2 - y1)
    if crop_side > 0:
        dx = (x2 - x1 - crop_side) // 2
        dy = (y2 - y1 - crop_side) // 2
        x1, x2 = x1 + dx, x1 + dx + crop_side
        y1, y2 = y1 + dy, y1 + dy + crop_side

    cropped = rgb[y1:y2, x1:x2]
    return Image.fromarray(cropped) if cropped.size > 0 else pil_img.convert("RGB")


def load_pil_inputs(
    image_path: Path | None,
    data_path: Path,
    num_inputs: int,
    crop_face: bool = True,
) -> tuple[List[Image.Image], List[str]]:
    """Load input PIL images (user photo or validation samples from `metadata.csv`)."""
    images: List[Image.Image] = []
    labels: List[str] = []

    if image_path is not None:
        with Image.open(image_path) as img:
            rgb_img = img.convert("RGB")
            if crop_face:
                rgb_img = detect_and_crop_face(rgb_img)
            images.append(rgb_img)
        labels.append(image_path.name)
    else:
        records = load_manifest(data_path, split="val")
        if not records:
            records = load_manifest(data_path, split=None)
        if not records:
            raise RuntimeError(f"No records found in {data_path}.")
        step = max(1, len(records) // max(1, num_inputs))
        selected = records[::step][:num_inputs]
        for rec in selected:
            with Image.open(rec.path) as img:
                images.append(img.convert("RGB"))
            labels.append(f"{Path(rec.path).name} (age={rec.age}, group={rec.age_group})")

    return images, labels


def _pil_list_to_normalized_tensors(images: List[Image.Image], image_size: int) -> torch.Tensor:
    transform = build_transform(image_size=image_size, is_train=False)
    return torch.stack([transform(img) for img in images], dim=0)


def _build_ragan_generator(ckpt_args: Dict[str, object], state_dict: Dict[str, torch.Tensor]) -> RAGANGenerator:
    smoke = bool(ckpt_args.get("smoke_test", False))
    num_groups = int(ckpt_args.get("num_age_groups", len(DEFAULT_AGE_BINS)))
    model = RAGANGenerator(num_age_groups=num_groups, base_channels=32 if smoke else 64)
    model.load_state_dict(state_dict)
    return model


def _build_ipcgan_generator(ckpt_args: Dict[str, object], state_dict: Dict[str, torch.Tensor]) -> IPCGANGenerator:
    smoke = bool(ckpt_args.get("smoke_test", False))
    num_groups = int(ckpt_args.get("num_age_groups", len(DEFAULT_AGE_BINS)))
    model = IPCGANGenerator(
        num_age_groups=num_groups,
        base_channels=32 if smoke else 64,
        num_res_blocks=3 if smoke else 6,
    )
    model.load_state_dict(state_dict)
    return model


def _build_stylegan_generator(
    ckpt_args: Dict[str, object], state_dict: Dict[str, torch.Tensor]
) -> tuple[StyleGAN2Generator, int, int]:
    smoke = bool(ckpt_args.get("smoke_test", False))
    image_size = int(ckpt_args.get("image_size", 128))
    z_dim = int(ckpt_args.get("z_dim", 256))
    w_dim = int(ckpt_args.get("w_dim", 256))
    num_groups = int(ckpt_args.get("num_age_groups", len(DEFAULT_AGE_BINS)))
    model = StyleGAN2Generator(
        resolution=image_size,
        z_dim=z_dim,
        w_dim=w_dim,
        num_classes=num_groups,
        base_channels=16 if smoke else 32,
        max_channels=128 if smoke else 256,
    )
    model.load_state_dict(state_dict)
    return model, z_dim, num_groups


def _rgb_to_hrfae_tensor(rgb_u8: np.ndarray, device: torch.device) -> torch.Tensor:
    arr = (rgb_u8.astype(np.float32) / 255.0) - HRFAE_MEAN[None, None, :]
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1))).unsqueeze(0).to(device)


def _enhance_soft_input(rgb_u8: np.ndarray, strength: float = 0.35) -> np.ndarray:
    """Apply mild detail boost to the HRFAE *input* so low-res source crops stay crisp at 1024px."""
    blur = cv2.GaussianBlur(rgb_u8, (0, 0), sigmaX=2.0).astype(np.float32)
    src = rgb_u8.astype(np.float32)
    return np.clip(src + strength * (src - blur), 0, 255).astype(np.uint8)


def _build_hrfae_masks(
    aligned_rgb: np.ndarray,
    dst_left: np.ndarray,
    dst_right: np.ndarray,
    size: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Create artifact-protection, inner-face, inner-face-soft, and hair-graying masks.

    Returns (protect[H,W,1], inner_face[H,W], inner_face_soft[H,W,1], hair_weight[H,W,1]).
    `protect` is ~1 where aging is applied freely and lower near eyes/brows/upper lip.
    """
    protect = np.ones((size, size), dtype=np.float32)
    for ex_t, ey_t in ((int(dst_left[0]), int(dst_left[1])), (int(dst_right[0]), int(dst_right[1]))):
        cv2.ellipse(protect, (ex_t, ey_t), (int(0.056 * size), int(0.022 * size)), 0, 0, 360, 0.12, -1)
        cv2.ellipse(
            protect,
            (ex_t, int(ey_t - 0.068 * size)),
            (int(0.082 * size), int(0.028 * size)),
            0,
            0,
            360,
            0.05,
            -1,
        )
    cv2.ellipse(protect, (int(0.5 * size), int(0.67 * size)), (int(0.095 * size), int(0.022 * size)), 0, 0, 360, 0.15, -1)
    protect = cv2.GaussianBlur(protect, (65, 65), 20)[..., None]

    inner_face = np.zeros((size, size), dtype=np.float32)
    cv2.ellipse(inner_face, (int(0.5 * size), int(0.52 * size)), (int(0.24 * size), int(0.34 * size)), 0, 0, 360, 1.0, -1)
    inner_face_soft = cv2.GaussianBlur(inner_face, (91, 91), 30)[..., None]

    # Hair mask strictly outside the inner face region (top hairline & temples only)
    ycrcb = cv2.cvtColor(aligned_rgb, cv2.COLOR_RGB2YCrCb)
    skin = (ycrcb[..., 1] > 133) & (ycrcb[..., 1] < 175) & (ycrcb[..., 2] > 77) & (ycrcb[..., 2] < 127)
    hsv = cv2.cvtColor(aligned_rgb, cv2.COLOR_RGB2HSV)
    dark_hair = (hsv[..., 2] < 100) & (~skin)

    head_outer = np.zeros((size, size), dtype=np.float32)
    cv2.ellipse(head_outer, (int(0.5 * size), int(0.45 * size)), (int(0.38 * size), int(0.46 * size)), 0, 0, 360, 1.0, -1)
    face_exclude = np.zeros((size, size), dtype=np.float32)
    cv2.ellipse(face_exclude, (int(0.5 * size), int(0.56 * size)), (int(0.27 * size), int(0.32 * size)), 0, 0, 360, 1.0, -1)

    temple_grad = np.zeros((size, size), dtype=np.float32)
    cv2.ellipse(temple_grad, (int(0.25 * size), int(0.38 * size)), (int(0.11 * size), int(0.16 * size)), 0, 0, 360, 1.0, -1)
    cv2.ellipse(temple_grad, (int(0.75 * size), int(0.38 * size)), (int(0.11 * size), int(0.16 * size)), 0, 0, 360, 1.0, -1)
    cv2.ellipse(temple_grad, (int(0.50 * size), int(0.18 * size)), (int(0.22 * size), int(0.11 * size)), 0, 0, 360, 0.8, -1)

    # No constant baseline: graying only happens in the temple / hairline regions, so dark
    # background pixels elsewhere in the head ellipse are never lightened.
    hair_only = (dark_hair & (head_outer > 0.5) & (face_exclude < 0.5)).astype(np.float32)
    hair_weight = cv2.GaussianBlur(hair_only * temple_grad, (41, 41), 14)[..., None]

    return protect, inner_face, inner_face_soft, hair_weight


def _apply_lab_color_match(
    src_rgb: np.ndarray,
    aged_rgb: np.ndarray,
    face_mask: np.ndarray,
    soft_mask: np.ndarray,
) -> np.ndarray:
    """Keep L and chroma variation from the aged output; only correct the mean a/b shift vs. the input face.

    Matching the std of a/b channels would flatten the redness / blotchiness that makes skin look older,
    so only the mean is matched, and the correction is feathered by `soft_mask`.
    """
    in_lab = cv2.cvtColor(src_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    out_lab = cv2.cvtColor(aged_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    m_bool = face_mask > 0.5
    if not np.any(m_bool):
        return aged_rgb
    soft = soft_mask[..., 0] if soft_mask.ndim == 3 else soft_mask
    for ch in (1, 2):
        mu_i = in_lab[..., ch][m_bool].mean()
        mu_o = out_lab[..., ch][m_bool].mean()
        out_lab[..., ch] += (mu_i - mu_o) * soft
    return cv2.cvtColor(np.clip(np.rint(out_lab), 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def _apply_hair_graying(aged_rgb: np.ndarray, hair_weight: np.ndarray, target_age: int) -> np.ndarray:
    """Apply gradual age-scaled graying at temples and hairline in LAB space."""
    if target_age < 45:
        return aged_rgb
    g_amt = min(0.55, (target_age - 38) / 50.0)
    lab = cv2.cvtColor(aged_rgb, cv2.COLOR_RGB2LAB).astype(np.float32)
    w = (g_amt * hair_weight)[..., 0]
    lab[..., 0] = np.clip(lab[..., 0] + 55.0 * w, 0, 230)
    lab[..., 1] = 128.0 + (lab[..., 1] - 128.0) * (1.0 - 0.7 * w)
    lab[..., 2] = 128.0 + (lab[..., 2] - 128.0) * (1.0 - 0.7 * w)
    return cv2.cvtColor(np.clip(np.rint(lab), 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB)


def _source_px_per_aligned_px(M_inv: np.ndarray) -> float:
    """Original-photo pixels covered by one aligned (HRFAE) pixel. Values < 1 mean the face was upscaled."""
    return float(np.sqrt(abs(np.linalg.det(M_inv[:, :2]))))


def _upscale_image(img: np.ndarray, k: int) -> np.ndarray:
    return img if k <= 1 else cv2.resize(img, None, fx=k, fy=k, interpolation=cv2.INTER_CUBIC)


def _paste_back_delta(
    orig_rgb: np.ndarray,
    base_aligned: np.ndarray,
    aged_aligned: np.ndarray,
    M_inv: np.ndarray,
    size: int,
    upscale: int = 1,
) -> np.ndarray:
    """Warp only the *change* (aged - base) back and add it to the untouched original photo.

    Small faces are upscaled many times to reach FFHQ scale, so warping the delta back is a big
    downscale. Bilinear sampling alone would alias into grainy/mottled skin, so the delta is
    low-passed to the output resolution first. With `upscale` > 1 the original is enlarged
    (bicubic) before the delta is added, so the aged face keeps more of HRFAE's detail.
    """
    k = max(1, int(upscale))
    diff = aged_aligned.astype(np.float32) - base_aligned.astype(np.float32)

    out_per_aligned = _source_px_per_aligned_px(M_inv) * k  # output pixels per aligned pixel
    if out_per_aligned < 0.9:
        diff = cv2.GaussianBlur(diff, (0, 0), sigmaX=0.5 / max(out_per_aligned, 1e-3))

    base_img = _upscale_image(orig_rgb, k)
    M_use = M_inv * float(k)

    paste_mask = np.zeros((size, size), dtype=np.float32)
    cv2.ellipse(paste_mask, (int(0.5 * size), int(0.49 * size)), (int(0.35 * size), int(0.45 * size)), 0, 0, 360, 1.0, -1)
    paste_mask = cv2.GaussianBlur(paste_mask, (111, 111), 35)

    oh, ow = base_img.shape[:2]
    diff_w = cv2.warpAffine(
        diff, M_use, (ow, oh), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0
    )
    mask_w = cv2.warpAffine(paste_mask, M_use, (ow, oh), flags=cv2.INTER_LINEAR)[..., None]
    return np.clip(base_img.astype(np.float32) + diff_w * mask_w, 0, 255).astype(np.uint8)


@torch.no_grad()
def _run_hrfae_inference(
    ckpt_path: Path,
    image_path: Path | None,
    data_path: Path,
    num_inputs: int,
    infer_dir: Path,
    device: torch.device,
    target_age: int | None,
    est_age: int = 22,
    alpha: float | None = None,
    tta: int = 2,
    sharpen: bool = True,
    graying: bool = True,
    paste_back: bool = True,
    image_size: int = 1024,
    detail_sigma: float = 1.0,
    soft_sigma: float = 4.0,
    protect_floor: float = 0.35,
    upscale: int = 2,
) -> Path:
    nets_mod = _load_module_from_path("hrfae_nets", HRFAE_DIR / "nets.py")

    state_dict = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    enc = nets_mod.Encoder().to(device).eval()
    dec = nets_mod.Decoder().to(device).eval()
    mlp_style = nets_mod.Mod_Net().to(device).eval()
    enc.load_state_dict(state_dict["enc_state_dict"])
    dec.load_state_dict(state_dict["dec_state_dict"])
    mlp_style.load_state_dict(state_dict["mlp_style_state_dict"])

    pil_inputs, labels = load_pil_inputs(image_path, data_path, num_inputs=num_inputs, crop_face=False)
    infer_dir.mkdir(parents=True, exist_ok=True)
    clamped_est = max(20, min(70, est_age))
    est_style = mlp_style(torch.tensor([clamped_est], dtype=torch.long, device=device))

    # Each variant: (inverse_fn mapping a delta back to the un-augmented frame, content code, skip feats, recon)
    Variant = Tuple[Callable[[np.ndarray], np.ndarray], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]

    def make_shift_inverse(dx: int, dy: int) -> Callable[[np.ndarray], np.ndarray]:
        Ms_inv = np.float32([[1, 0, -dx], [0, 1, -dy]])

        def inv(d: np.ndarray) -> np.ndarray:
            h, w = d.shape[:2]
            return cv2.warpAffine(
                np.ascontiguousarray(d), Ms_inv, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
            )

        return inv

    def add_variant(variants: List[Variant], img_u8: np.ndarray, inverse: Callable[[np.ndarray], np.ndarray]) -> None:
        x = _rgb_to_hrfae_tensor(img_u8, device)
        c, s1, s2 = enc(x)
        recon = dec(c, est_style, s1, s2)[0]  # depends only on est_age -> computed once per variant
        variants.append((inverse, c, s1, s2, recon))

    def prepare_variants(crisp_rgb: np.ndarray) -> List[Variant]:
        """Run the encoder + identity (recon) pass once per TTA variant; reused for every target age."""
        variants: List[Variant] = []
        add_variant(variants, crisp_rgb, lambda d: d)
        if tta >= 2:
            add_variant(
                variants,
                np.ascontiguousarray(crisp_rgb[:, ::-1, :]),
                lambda d: np.ascontiguousarray(d[:, ::-1, :]),
            )
        if tta >= 4:
            h, w = crisp_rgb.shape[:2]
            for dx, dy in ((6, 0), (-6, 0)):
                Ms = np.float32([[1, 0, dx], [0, 1, dy]])
                shifted = cv2.warpAffine(crisp_rgb, Ms, (w, h), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)
                add_variant(variants, shifted, make_shift_inverse(dx, dy))
        return variants

    def delta_from_variants(variants: List[Variant], tgt_age: int) -> np.ndarray:
        clamped_tgt = max(20, min(70, tgt_age))
        if clamped_tgt != tgt_age:
            print(f"[HRFAE] Note: trained age range is 20-70; clamping requested age {tgt_age} -> {clamped_tgt}.")
        tgt_style = mlp_style(torch.tensor([clamped_tgt], dtype=torch.long, device=device))
        deltas = []
        for inverse, c, s1, s2, recon in variants:
            aged = dec(c, tgt_style, s1, s2)[0]
            d = (aged - recon).detach().cpu().permute(1, 2, 0).numpy()
            deltas.append(inverse(np.ascontiguousarray(d)))
        return np.ascontiguousarray(np.mean(deltas, axis=0), dtype=np.float32)

    def synthesize_for_age(
        orig_rgb: np.ndarray,
        crisp_aligned: np.ndarray,
        M_inv: np.ndarray,
        masks: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray],
        variants: List[Variant],
        tgt_age: int,
    ) -> Tuple[np.ndarray, np.ndarray]:
        protect, inner_face, inner_face_soft, hair_weight = masks
        eff_alpha = alpha if alpha is not None else (1.0 + 0.25 * max(0.0, min(1.0, (tgt_age - 35) / 30.0)))
        delta = delta_from_variants(variants, tgt_age)

        # Keep fine detail (wrinkles, under-eye lines) everywhere except right on eyes/brows/upper lip,
        # where the delta is heavily smoothed and its strength reduced to avoid GAN artifacts.
        s = image_size / 1024.0
        d_fine = cv2.GaussianBlur(delta, (0, 0), sigmaX=max(0.5, detail_sigma * s))
        d_soft = cv2.GaussianBlur(delta, (0, 0), sigmaX=max(1.0, soft_sigma * s))
        w = 1.0 - protect  # ~1 on protected zones, ~0 elsewhere (shape H,W,1)
        delta_mix = d_fine * (1.0 - w) + d_soft * w
        strength = np.maximum(protect, protect_floor)

        aligned_01 = crisp_aligned.astype(np.float32) / 255.0
        aged_01 = np.clip(aligned_01 + eff_alpha * delta_mix * strength * inner_face_soft, 0.0, 1.0)
        aged_u8 = _apply_lab_color_match(
            crisp_aligned, np.rint(aged_01 * 255.0).astype(np.uint8), inner_face, inner_face_soft
        )
        if graying:
            aged_u8 = _apply_hair_graying(aged_u8, hair_weight, tgt_age)
        composite = (
            _paste_back_delta(orig_rgb, crisp_aligned, aged_u8, M_inv, image_size, upscale=upscale) if paste_back else aged_u8
        )
        return aged_u8, composite

    if target_age is not None:
        aligned_pairs = []
        composites = []
        for pil_img in pil_inputs:
            orig_rgb = np.array(pil_img)
            aligned_rgb, M_inv, dst_left, dst_right = align_face_ffhq(orig_rgb, output_size=image_size)
            crisp_aligned = _enhance_soft_input(aligned_rgb) if sharpen else aligned_rgb
            masks = _build_hrfae_masks(aligned_rgb, dst_left, dst_right, image_size)
            variants = prepare_variants(crisp_aligned)
            aged_aligned, comp = synthesize_for_age(orig_rgb, crisp_aligned, M_inv, masks, variants, target_age)
            aligned_pairs.append((crisp_aligned, aged_aligned))
            left_img = _upscale_image(orig_rgb, upscale) if paste_back else crisp_aligned
            composites.append((left_img, comp))

        single_out = infer_dir / f"age_{target_age}.png"
        compare_out = infer_dir / f"comparison_age_{target_age}.png"
        if len(composites) == 1:
            Image.fromarray(composites[0][1]).save(single_out)
            comp_pair = np.concatenate([composites[0][0], composites[0][1]], axis=1)
            Image.fromarray(comp_pair).save(compare_out)
        else:
            comp_t = torch.stack([torch.from_numpy(c[1].transpose(2, 0, 1).copy()).float() / 127.5 - 1.0 for c in composites])
            save_sample_grid(comp_t, single_out, nrow=min(4, len(composites)))
            rows_t = []
            for src_np, dst_np in aligned_pairs:
                rows_t.append(torch.from_numpy(src_np.transpose(2, 0, 1).copy()).float() / 127.5 - 1.0)
                rows_t.append(torch.from_numpy(dst_np.transpose(2, 0, 1).copy()).float() / 127.5 - 1.0)
            save_sample_grid(torch.stack(rows_t), compare_out, nrow=2)

        print(f"[HRFAE] Checkpoint: {ckpt_path} ({image_size}x{image_size}, residual + tta={tta})")
        print(
            f"[HRFAE] detail_sigma={detail_sigma} soft_sigma={soft_sigma} protect_floor={protect_floor} "
            f"alpha={'auto' if alpha is None else alpha} est_age={clamped_est}"
        )
        print(f"[HRFAE] Inputs: {', '.join(labels)}")
        print(f"[HRFAE] Saved aged output (age={target_age}) -> {single_out}")
        print(f"[HRFAE] Saved side-by-side comparison -> {compare_out}")
        return single_out

    out_path = infer_dir / "age_progression.png"
    grid_rows = []
    for pil_img in pil_inputs:
        orig_rgb = np.array(pil_img)
        aligned_rgb, M_inv, dst_left, dst_right = align_face_ffhq(orig_rgb, output_size=image_size)
        crisp_aligned = _enhance_soft_input(aligned_rgb) if sharpen else aligned_rgb
        masks = _build_hrfae_masks(aligned_rgb, dst_left, dst_right, image_size)
        variants = prepare_variants(crisp_aligned)  # encoder + recon run once, reused for all ages

        row_tiles = [crisp_aligned]
        for age_val in HRFAE_DEFAULT_AGES:
            aged_aligned, _ = synthesize_for_age(orig_rgb, crisp_aligned, M_inv, masks, variants, age_val)
            row_tiles.append(aged_aligned)
        grid_rows.append(np.concatenate(row_tiles, axis=1))

    full_grid = np.concatenate(grid_rows, axis=0)
    # Downscale wide multi-tile grid slightly if needed so viewers open it cleanly
    max_w = 3072
    if full_grid.shape[1] > max_w:
        scale = max_w / full_grid.shape[1]
        full_grid = cv2.resize(full_grid, (max_w, int(round(full_grid.shape[0] * scale))), interpolation=cv2.INTER_AREA)
    Image.fromarray(full_grid).save(out_path)
    print(f"[HRFAE] Checkpoint: {ckpt_path} ({image_size}x{image_size}, residual + tta={tta})")
    print(f"[HRFAE] Inputs: {', '.join(labels)}")
    print(f"[HRFAE] Saved grid (Input | {' | '.join(str(a) for a in HRFAE_DEFAULT_AGES)}) -> {out_path}")
    return out_path


@torch.no_grad()
def run_model_inference(
    model_name: str,
    ckpt_path: Path,
    image_path: Path | None,
    data_path: Path,
    num_inputs: int,
    out_dir: Path,
    device: torch.device,
    target_age: int | None = None,
    crop_face: bool = True,
    hrfae_size: int = 1024,
    est_age: int = 22,
    alpha: float | None = None,
    tta: int = 2,
    sharpen: bool = True,
    graying: bool = True,
    paste_back: bool = True,
    detail_sigma: float = 1.0,
    soft_sigma: float = 4.0,
    protect_floor: float = 0.35,
    upscale: int = 2,
) -> Path:
    """Run inference for one model and save age-progression outputs."""
    infer_dir = out_dir / model_name / "inference"

    if model_name == "hrfae":
        return _run_hrfae_inference(
            ckpt_path=ckpt_path,
            image_path=image_path,
            data_path=data_path,
            num_inputs=num_inputs,
            infer_dir=infer_dir,
            device=device,
            target_age=target_age,
            est_age=est_age,
            alpha=alpha,
            tta=tta,
            sharpen=sharpen,
            graying=graying,
            paste_back=paste_back,
            image_size=hrfae_size,
            detail_sigma=detail_sigma,
            soft_sigma=soft_sigma,
            protect_floor=protect_floor,
            upscale=upscale,
        )

    ckpt = torch.load(str(ckpt_path), map_location=device, weights_only=False)
    ckpt_args = dict(ckpt.get("args", {}))
    image_size = int(ckpt_args.get("image_size", 128))
    target_group = age_to_group(target_age, DEFAULT_AGE_BINS) if target_age is not None else None

    if model_name in ("ragan", "ipcgan"):
        num_groups = int(ckpt_args.get("num_age_groups", len(DEFAULT_AGE_BINS)))
        if model_name == "ragan":
            G = _build_ragan_generator(ckpt_args, ckpt["G"]).to(device).eval()
        else:
            G = _build_ipcgan_generator(ckpt_args, ckpt["G"]).to(device).eval()

        pil_inputs, labels = load_pil_inputs(image_path, data_path, num_inputs=num_inputs, crop_face=crop_face)
        inputs = _pil_list_to_normalized_tensors(pil_inputs, image_size=image_size).to(device)

        if target_group is not None:
            group_idx = min(target_group, num_groups - 1)
            tgt = torch.full((inputs.shape[0],), group_idx, dtype=torch.long, device=device)
            generated = G(inputs, tgt)

            single_out = infer_dir / f"age_{target_age}.png"
            compare_out = infer_dir / f"comparison_age_{target_age}.png"
            save_sample_grid(generated, single_out, nrow=min(4, inputs.shape[0]))
            compare_rows = [torch.cat([inputs[i : i + 1], generated[i : i + 1]], dim=0) for i in range(inputs.shape[0])]
            save_sample_grid(torch.cat(compare_rows, dim=0), compare_out, nrow=2)

            bin_label = DEFAULT_AGE_BINS[group_idx][2]
            print(f"[{model_name.upper()}] Checkpoint: {ckpt_path}")
            print(f"[{model_name.upper()}] Inputs: {', '.join(labels)}")
            print(f"[{model_name.upper()}] Target age={target_age} -> group {group_idx} ({bin_label})")
            print(f"[{model_name.upper()}] Saved aged output -> {single_out}")
            print(f"[{model_name.upper()}] Saved side-by-side comparison -> {compare_out}")
            return single_out

        out_path = infer_dir / "age_progression.png"
        rows: List[torch.Tensor] = []
        for idx in range(inputs.shape[0]):
            src = inputs[idx : idx + 1]
            row_tiles = [src]
            for age_group in range(num_groups):
                tgt = torch.full((1,), age_group, dtype=torch.long, device=device)
                row_tiles.append(G(src, tgt))
            rows.append(torch.cat(row_tiles, dim=0))

        grid = torch.cat(rows, dim=0)
        save_sample_grid(grid, out_path, nrow=1 + num_groups)
        print(f"[{model_name.upper()}] Checkpoint: {ckpt_path}")
        print(f"[{model_name.upper()}] Inputs: {', '.join(labels)}")
        print(f"[{model_name.upper()}] Saved grid (Input | {' | '.join(b[2] for b in DEFAULT_AGE_BINS[:num_groups])}) -> {out_path}")
        return out_path

    if model_name == "stylegan2_ada":
        state_key = "G_ema" if "G_ema" in ckpt else "G"
        G, z_dim, num_groups = _build_stylegan_generator(ckpt_args, ckpt[state_key])
        G = G.to(device).eval()

        z = torch.randn(num_inputs, z_dim, device=device)
        if num_groups > 0 and target_group is not None:
            group_idx = min(target_group, num_groups - 1)
            c = torch.full((num_inputs,), group_idx, dtype=torch.long, device=device)
            grid = G(z, c)
            out_path = infer_dir / f"age_{target_age}.png"
            save_sample_grid(grid, out_path, nrow=min(4, num_inputs))
            print(f"[STYLEGAN2-ADA] Checkpoint: {ckpt_path} ({state_key})")
            print(f"[STYLEGAN2-ADA] Target age={target_age} -> group {group_idx} ({DEFAULT_AGE_BINS[group_idx][2]})")
            print(f"[STYLEGAN2-ADA] Saved output -> {out_path}")
            return out_path

        out_path = infer_dir / "age_progression.png"
        if num_groups > 0:
            rows = []
            for idx in range(num_inputs):
                z_rep = z[idx : idx + 1].repeat(num_groups, 1)
                c = torch.arange(num_groups, dtype=torch.long, device=device)
                rows.append(G(z_rep, c))
            grid = torch.cat(rows, dim=0)
            nrow = num_groups
            cols_desc = " | ".join(b[2] for b in DEFAULT_AGE_BINS[:num_groups])
        else:
            grid = G(z, None)
            nrow = min(4, num_inputs)
            cols_desc = "unconditional"

        save_sample_grid(grid, out_path, nrow=nrow)
        print(f"[STYLEGAN2-ADA] Checkpoint: {ckpt_path} ({state_key})")
        print(f"[STYLEGAN2-ADA] Saved grid ({cols_desc}) -> {out_path}")
        return out_path

    raise ValueError(f"Unsupported model: {model_name}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run inference with HRFAE, RAGAN, IPCGAN, or StyleGAN2-ADA.")
    parser.add_argument(
        "--model",
        type=str,
        default="hrfae",
        choices=["all", *ALL_MODELS],
        help="Model to run inference for (default: hrfae pretrained high-res model).",
    )
    parser.add_argument("--checkpoint", type=Path, default=None, help="Explicit checkpoint path (when --model is a single model).")
    parser.add_argument("--image", type=Path, default=None, help="Input face image path (recommended for hrfae/ragan/ipcgan).")
    parser.add_argument("--target-age", type=int, default=None, help="Target age (0-116; HRFAE operates on 20-70).")
    parser.add_argument("--prompt-age", action="store_true", help="Prompt interactively in the terminal for the target age.")
    parser.add_argument("--est-age", type=int, default=22, help="Estimated current age of the input face for HRFAE residual blending.")
    parser.add_argument("--alpha", type=float, default=None, help="Residual aging strength multiplier (default: auto 1.0-1.25 by target age; try 1.3-1.6 for stronger aging).")
    parser.add_argument("--detail-sigma", type=float, default=1.0, help="Gaussian sigma (at 1024px) for the aging delta on free skin areas; lower keeps more wrinkle detail.")
    parser.add_argument("--soft-sigma", type=float, default=4.0, help="Gaussian sigma (at 1024px) for the aging delta near eyes/brows/upper lip.")
    parser.add_argument("--protect-floor", type=float, default=0.35, help="Minimum aging strength (0-1) in the eye/brow/lip protection zones.")
    parser.add_argument("--upscale", type=int, default=2, help="Enlarge the original photo by this integer factor before pasting the aged face back (helps small faces keep detail; 1 = off).")
    parser.add_argument("--tta", type=int, default=2, choices=[1, 2, 4], help="Test-time averaging passes for HRFAE (1, 2=flip, 4=shift+flip).")
    parser.add_argument("--hrfae-size", type=int, default=1024, help="Inference resolution for HRFAE (default: 1024).")
    parser.add_argument("--no-sharpen", action="store_true", help="Disable mild input detail enhancement before HRFAE.")
    parser.add_argument("--no-graying", action="store_true", help="Disable age-scaled hair/temple graying in HRFAE.")
    parser.add_argument("--no-paste-back", action="store_true", help="Save aligned 1024x1024 crop instead of pasting back onto original photo.")
    parser.add_argument("--no-crop-face", action="store_true", help="Disable automatic OpenCV face cropping for UTKFace models.")
    parser.add_argument("--data-path", type=Path, default=PROJECT_ROOT / "data" / "processed" / "metadata.csv", help="Manifest CSV for sampling validation inputs.")
    parser.add_argument("--num-inputs", type=int, default=4, help="Number of validation faces (or latent seeds for StyleGAN2-ADA).")
    parser.add_argument("--out-dir", type=Path, default=PROJECT_ROOT / "outputs", help="Base outputs directory.")
    parser.add_argument("--device", type=str, default="auto")
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)
    device = resolve_device(args.device)

    target_age = args.target_age
    if args.prompt_age and target_age is None:
        raw = input("Enter target age (20-70 for HRFAE, 0-116 for UTKFace models, or blank for all): ").strip()
        if raw:
            target_age = int(raw)

    if target_age is not None and not (0 <= target_age <= 116):
        raise ValueError(f"--target-age must be between 0 and 116, got {target_age}.")

    if args.model == "all":
        selected = list(TRAINED_MODELS)
        if HRFAE_DEFAULT_CKPT.exists():
            selected.insert(0, "hrfae")
    else:
        selected = [args.model]

    if args.checkpoint is not None and len(selected) > 1:
        raise ValueError("--checkpoint can only be used when --model specifies a single model.")

    for name in selected:
        ckpt_path = args.checkpoint if args.checkpoint is not None else find_latest_checkpoint(name)
        run_model_inference(
            model_name=name,
            ckpt_path=ckpt_path,
            image_path=args.image,
            data_path=args.data_path,
            num_inputs=args.num_inputs,
            out_dir=args.out_dir,
            device=device,
            target_age=target_age,
            crop_face=not args.no_crop_face,
            hrfae_size=args.hrfae_size,
            est_age=args.est_age,
            alpha=args.alpha,
            tta=args.tta,
            sharpen=not args.no_sharpen,
            graying=not args.no_graying,
            paste_back=not args.no_paste_back,
            detail_sigma=args.detail_sigma,
            soft_sigma=args.soft_sigma,
            protect_floor=args.protect_floor,
            upscale=args.upscale,
        )


if __name__ == "__main__":
    main()