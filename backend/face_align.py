"""5-point face alignment to the standard ArcFace 112x112 template.

Used by BOTH training (training/prepare_data.py) and the live app (face_engine.py),
so the model always sees faces cropped exactly the same way it was trained on.
A mismatch here (e.g. training on 160x160 MTCNN crops, serving 112x112 aligned crops)
silently destroys accuracy.
"""
import numpy as np
import cv2
from PIL import Image, ImageOps

# InsightFace / ArcFace reference landmarks for a 112x112 crop:
# left eye, right eye, nose tip, left mouth corner, right mouth corner (image coordinates).
ARCFACE_TEMPLATE = np.array(
    [
        [38.2946, 51.6963],
        [73.5318, 51.5014],
        [56.0252, 71.7366],
        [41.5493, 92.3655],
        [70.7299, 92.2041],
    ],
    dtype=np.float32,
)


def norm_crop(img_rgb: np.ndarray, landmarks5: np.ndarray, size: int = 112) -> np.ndarray:
    """Similarity-warp the face so its 5 landmarks land on the ArcFace template."""
    dst = ARCFACE_TEMPLATE * (size / 112.0)
    M, _ = cv2.estimateAffinePartial2D(landmarks5.astype(np.float32), dst, method=cv2.LMEDS)
    if M is None:
        raise ValueError("could not estimate alignment transform")
    return cv2.warpAffine(img_rgb, M, (size, size), borderValue=0.0)


def load_rgb(path_or_img) -> Image.Image:
    """Open an image, apply the EXIF rotation phones write, return RGB."""
    img = path_or_img if isinstance(path_or_img, Image.Image) else Image.open(path_or_img)
    img = ImageOps.exif_transpose(img)
    return img.convert("RGB")


class FaceAligner:
    """MTCNN detection + 5-point alignment.

    When a photo has several faces, the most prominent one is kept
    (large and close to the centre), which is what the person who
    uploaded the photo almost always means.
    """

    def __init__(self, device: str = "cpu", min_prob: float = 0.90, size: int = 112):
        from facenet_pytorch import MTCNN

        self.mtcnn = MTCNN(keep_all=True, device=device, post_process=False)
        self.min_prob = min_prob
        self.size = size

    def _pick(self, boxes, probs, w, h):
        best, best_score = None, -1e18
        cx, cy = w / 2.0, h / 2.0
        for i, (b, p) in enumerate(zip(boxes, probs)):
            if p is None or p < self.min_prob:
                continue
            area = max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])
            bx, by = (b[0] + b[2]) / 2.0, (b[1] + b[3]) / 2.0
            off = ((bx - cx) ** 2 + (by - cy) ** 2)
            score = area - 2.0 * off
            if score > best_score:
                best, best_score = i, score
        return best

    def align(self, path_or_img):
        """Return a 112x112 RGB uint8 aligned face, or None if no face is found."""
        img = load_rgb(path_or_img)
        # Very large phone photos slow MTCNN down and spike RAM without helping alignment.
        max_side = 1024
        if max(img.size) > max_side:
            s = max_side / max(img.size)
            img = img.resize((int(img.width * s), int(img.height * s)), Image.BILINEAR)
        face = self._detect_align(img)
        if face is None:
            # Tightly cropped photos (passport/ID style, dataset crops) often fail detection
            # because MTCNN needs some context around the face: retry on a padded canvas.
            pad = int(0.35 * max(img.size))
            canvas = Image.new("RGB", (img.width + 2 * pad, img.height + 2 * pad), (0, 0, 0))
            canvas.paste(img, (pad, pad))
            face = self._detect_align(canvas)
        return face

    def _detect_align(self, img):
        boxes, probs, points = self.mtcnn.detect(img, landmarks=True)
        if boxes is None or points is None:
            return None
        i = self._pick(boxes, probs, img.width, img.height)
        if i is None:
            return None
        return norm_crop(np.asarray(img), np.asarray(points[i]), self.size)
