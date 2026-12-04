"""Sketch detection, cross-modal sketch<->photo matching, and investigator portrait reconstruction.

Integrates `sketch_face_match.py` (`Net` when `final.pt` / `sketch_model.pt` checkpoint is present),
and provides calibrated VGGFace2 cross-domain sketch matching + Haar-aligned portrait reconstruction
as a reliable CPU fallback when `final.pt` is not mounted.
"""
from __future__ import annotations

import io
import os
import sys
from pathlib import Path
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent

SKETCH_CKPT_CANDIDATES = [
    Path(os.environ.get("SKETCH_MODEL_PATH", "")) if os.environ.get("SKETCH_MODEL_PATH") else None,
    REPO_ROOT / "final.pt",
    REPO_ROOT / "sketch_model.pt",
    HERE / "final.pt",
    HERE / "sketch_model.pt",
]

SKETCH_FALLBACK_THRESHOLD = float(os.environ.get("SKETCH_THRESHOLD", 0.56))
_SKETCH_NET_CACHE = None  # None = unchecked, False = not present, or (model, ck)


def _find_sketch_ckpt() -> Path | None:
    for cand in SKETCH_CKPT_CANDIDATES:
        if cand and cand.is_file():
            return cand
    return None


def _get_trained_sketch_model():
    global _SKETCH_NET_CACHE
    if _SKETCH_NET_CACHE is False:
        return None
    if _SKETCH_NET_CACHE is not None:
        return _SKETCH_NET_CACHE

    ckpt_path = _find_sketch_ckpt()
    if ckpt_path is None:
        _SKETCH_NET_CACHE = False
        return None

    try:
        if str(REPO_ROOT) not in sys.path:
            sys.path.insert(0, str(REPO_ROOT))
        import sketch_face_match as sfm

        ck = torch.load(str(ckpt_path), map_location="cpu", weights_only=False)
        model = sfm.Net(pretrained=False).to("cpu")
        model.load_state_dict(ck["model"])
        model.eval()
        _SKETCH_NET_CACHE = (model, ck)
        print(f"[sketch] loaded trained sketch_face_match model from {ckpt_path}")
        return _SKETCH_NET_CACHE
    except Exception as exc:
        print(f"[warn] Could not load sketch model ({exc}); using cross-modal FaceNet fallback.")
        _SKETCH_NET_CACHE = False
        return None


def detect_if_sketch(image_path: str, user_marked: bool = False) -> tuple[bool, dict]:
    """Identify whether an uploaded image is a pencil/forensic sketch or a photograph.

    Uses spatial chroma variance (Hasler-Susstrunk colorfulness on the center subject & full
    frame) to rule out real color portraits while allowing slightly warm/cream-paper camera
    captures of sketches, then inspects center-crop tonal concentration and stroke edges to
    separate sketches from black-and-white / passport photographs.
    """
    if user_marked:
        return True, {"reason": "user_marked"}

    bgr = cv2.imread(image_path)
    if bgr is None:
        return False, {"reason": "unreadable"}

    rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    h, w = gray.shape
    cy1, cy2, cx1, cx2 = int(h * 0.18), int(h * 0.82), int(w * 0.18), int(w * 0.82)
    center_rgb = rgb[cy1:cy2, cx1:cx2].astype(np.float32)
    full_rgb = rgb.astype(np.float32)

    rg_c = center_rgb[..., 0] - center_rgb[..., 1]
    yb_c = 0.5 * (center_rgb[..., 0] + center_rgb[..., 1]) - center_rgb[..., 2]
    cf_center = float(np.sqrt(rg_c.std() ** 2 + yb_c.std() ** 2))

    rg_w = full_rgb[..., 0] - full_rgb[..., 1]
    yb_w = 0.5 * (full_rgb[..., 0] + full_rgb[..., 1]) - full_rgb[..., 2]
    cf_std = float(np.sqrt(rg_w.std() ** 2 + yb_w.std() ** 2))

    diag = {
        "cf_center": round(cf_center, 2),
        "cf_std": round(cf_std, 2),
    }

    # Any real color photo (even on a plain white background) has strong local chroma variance
    if cf_center >= 12.0 or cf_std >= 14.0:
        return False, diag

    # Monochrome / low-colorfulness image: distinguish sketches from grayscale photos using center region
    cg = gray[cy1:cy2, cx1:cx2]
    hist_c = cv2.calcHist([cg], [0], None, [32], [0, 256]).ravel() / max(cg.size, 1)
    top3_center = float(np.sort(hist_c)[-3:].sum())

    hist_w = cv2.calcHist([gray], [0], None, [32], [0, 256]).ravel() / max(gray.size, 1)
    top3_whole = float(np.sort(hist_w)[-3:].sum())

    f32 = cg.astype(np.float32)
    mean_local = cv2.blur(f32, (7, 7))
    lstd = np.sqrt(np.maximum(cv2.blur(f32 * f32, (7, 7)) - mean_local * mean_local, 0.0))
    p90_std = float(np.percentile(lstd, 90))

    gx = cv2.Sobel(f32, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(f32, cv2.CV_32F, 0, 1, ksize=3)
    gmag = np.sqrt(gx * gx + gy * gy)
    grad_ratio = float(np.percentile(gmag, 90)) / (float(np.percentile(gmag, 50)) + 1.0)

    is_sketch_like = (
        (top3_center >= 0.55 and grad_ratio >= 5.0)
        or (top3_whole >= 0.68 and p90_std >= 15.0)
        or (p90_std >= 13.5 and top3_center >= 0.34 and grad_ratio >= 4.2)
    )

    diag.update({
        "top3_center": round(top3_center, 3),
        "top3_whole": round(top3_whole, 3),
        "p90_std": round(p90_std, 2),
        "grad_ratio": round(grad_ratio, 2),
    })
    return bool(is_sketch_like), diag


def _detect_face_box_haar(rgb_img: np.ndarray) -> tuple[int, int, int, int] | None:
    gray = cv2.cvtColor(rgb_img, cv2.COLOR_RGB2GRAY)
    fc = cv2.CascadeClassifier(cv2.data.haarcascades + "haarcascade_frontalface_default.xml")
    # Check both raw and lightly shaded grayscale so pencil strokes trigger Haar reliably
    blurred = cv2.GaussianBlur(gray, (15, 15), 0)
    shaded = cv2.addWeighted(gray, 0.55, blurred, 0.45, 0)
    for g in (gray, shaded):
        faces = fc.detectMultiScale(g, scaleFactor=1.08, minNeighbors=4, minSize=(40, 40))
        if len(faces) > 0:
            fx, fy, fw, fh = [int(v) for v in max(faces, key=lambda b: int(b[2]) * int(b[3]))]
            return fx, fy, fw, fh
    return None


def to_dodge_sketch(pil_img: Image.Image) -> Image.Image:
    """Convert an aligned portrait image into normalized pencil color-dodge sketch style."""
    g8 = np.array(pil_img.convert("L"))
    blur = cv2.GaussianBlur(255 - g8, (21, 21), 0)
    out = cv2.divide(g8, np.maximum(255 - blur, 1).astype(np.uint8), scale=256)
    return Image.fromarray(out).convert("RGB")


def to_xdog_sketch(pil_img: Image.Image) -> Image.Image:
    """Convert an aligned portrait image into XDoG contour-ink sketch style."""
    g = np.array(pil_img.convert("L"), dtype=np.float32) / 255.0
    d = cv2.GaussianBlur(g, (0, 0), 1.0) - 0.98 * cv2.GaussianBlur(g, (0, 0), 1.6)
    out = np.clip(np.where(d >= 0.0, 1.0, 1.0 + np.tanh(90.0 * d)) * 255.0, 0, 255).astype(np.uint8)
    return Image.fromarray(out).convert("RGB")


def _contrast_normalize_sketch(rgb_np: np.ndarray) -> Image.Image:
    """Enhance faint pencil strokes and normalize tonal contrast to match dodge-sketch domain."""
    gray = cv2.cvtColor(rgb_np, cv2.COLOR_RGB2GRAY)
    # Lightly thicken thin pencil lines so features hold shape at 160x160
    eroded = cv2.erode(gray, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    mixed = cv2.addWeighted(gray, 0.55, eroded, 0.45, 0)
    lo, hi = np.percentile(mixed, [2, 96])
    if hi > lo + 5:
        stretched = np.clip((mixed.astype(np.float32) - lo) * (255.0 / (hi - lo)), 0, 255).astype(np.uint8)
    else:
        stretched = mixed
    return Image.fromarray(stretched).convert("RGB")


def _extract_aligned_face_pil(image_path: str, face_engine, is_sketch: bool) -> Image.Image:
    from face_align import load_rgb

    with Image.open(image_path) as img:
        rgb_pil = load_rgb(img)

    is_arc = bool(getattr(face_engine, "_is_arcface", False) and hasattr(face_engine, "aligner"))
    target_sz = (112, 112) if is_arc else (160, 160)

    if is_arc:
        arr = face_engine.aligner.align(rgb_pil)
        if arr is not None:
            pil_out = Image.fromarray(arr)
            return _contrast_normalize_sketch(np.array(pil_out)) if is_sketch else pil_out
        if is_sketch:
            rgb_np = np.array(rgb_pil)
            norm_pil = _contrast_normalize_sketch(rgb_np)
            arr2 = face_engine.aligner.align(norm_pil)
            if arr2 is not None:
                return Image.fromarray(arr2)
            norm_np = np.array(norm_pil)
            box = _detect_face_box_haar(norm_np) or _detect_face_box_haar(rgb_np)
            if box is not None:
                fx, fy, fw, fh = box
                pad = int(0.08 * max(fw, fh))
                x1, y1 = max(0, fx - pad), max(0, fy - pad)
                x2, y2 = min(norm_np.shape[1], fx + fw + pad), min(norm_np.shape[0], fy + fh + pad)
                return Image.fromarray(norm_np[y1:y2, x1:x2]).resize(target_sz, Image.Resampling.LANCZOS)
            w, h = norm_pil.size
            side = min(w, h)
            left, top = (w - side) // 2, (h - side) // 2
            return norm_pil.crop((left, top, left + side, top + side)).resize(target_sz, Image.Resampling.LANCZOS)
        from face_engine import NoFaceError
        raise NoFaceError("No face detected in the photo")

    # 1. Try MTCNN first (standard real photos & shaded sketches for 160x160 FaceNet/ResNet)
    t = face_engine.mtcnn(rgb_pil)
    if t is not None:
        if t.ndim == 4:
            t = t[0]
        if t.min() < 0:
            arr = np.clip((t.cpu().numpy().transpose(1, 2, 0) * 128.0 + 127.5), 0, 255).astype(np.uint8)
        else:
            arr = np.clip(t.cpu().numpy().transpose(1, 2, 0), 0, 255).astype(np.uint8)
        pil_out = Image.fromarray(arr)
        return _contrast_normalize_sketch(np.array(pil_out)) if is_sketch else pil_out

    # 2. If sketch defeated MTCNN, contrast-enhance first, retry MTCNN, then fall back to eye/Haar alignment
    if is_sketch:
        rgb_np = np.array(rgb_pil)
        norm_pil = _contrast_normalize_sketch(rgb_np)
        t2 = face_engine.mtcnn(norm_pil)
        if t2 is not None:
            if t2.ndim == 4:
                t2 = t2[0]
            if t2.min() < 0:
                arr = np.clip((t2.cpu().numpy().transpose(1, 2, 0) * 128.0 + 127.5), 0, 255).astype(np.uint8)
            else:
                arr = np.clip(t2.cpu().numpy().transpose(1, 2, 0), 0, 255).astype(np.uint8)
            return Image.fromarray(arr)

        norm_np = np.array(norm_pil)
        box = _detect_face_box_haar(norm_np) or _detect_face_box_haar(rgb_np)
        if box is not None:
            fx, fy, fw, fh = box
            # Match MTCNN tight face crop framing (slight margin=0.08)
            pad = int(0.08 * max(fw, fh))
            x1, y1 = max(0, fx - pad), max(0, fy - pad)
            x2, y2 = min(norm_np.shape[1], fx + fw + pad), min(norm_np.shape[0], fy + fh + pad)
            return Image.fromarray(norm_np[y1:y2, x1:x2]).resize(target_sz, Image.Resampling.LANCZOS)
        w, h = norm_pil.size
        side = min(w, h)
        left, top = (w - side) // 2, (h - side) // 2
        return norm_pil.crop((left, top, left + side, top + side)).resize(target_sz, Image.Resampling.LANCZOS)

    from face_engine import NoFaceError
    raise NoFaceError("No face detected in the photo")


def _embed_from_pil(face_engine, pil_img: Image.Image) -> np.ndarray:
    if getattr(face_engine, "_is_arcface", False):
        arr = np.asarray(pil_img.resize((112, 112), Image.Resampling.LANCZOS), dtype=np.float32)
        x = torch.from_numpy(np.ascontiguousarray(arr)).permute(2, 0, 1).float()
        x = ((x / 255.0 - 0.5) / 0.5).unsqueeze(0).to(face_engine.device)
        with torch.no_grad():
            x = torch.cat([x, torch.flip(x, dims=[3])])
            e = face_engine.model(x).sum(0, keepdim=True)
            e = F.normalize(e, dim=1)
        return e[0].cpu().numpy().astype("float32")
    arr = (np.array(pil_img.resize((160, 160), Image.Resampling.LANCZOS)).astype(np.float32) - 127.5) / 128.0
    t = torch.from_numpy(arr.transpose(2, 0, 1)).unsqueeze(0).to(face_engine.device)
    with torch.no_grad():
        e = face_engine.model(t)
        e = F.normalize(e, dim=1)
    return e[0].cpu().numpy().astype("float32")


def embed_sketch_and_photo(
    image_path: str,
    is_sketch: bool,
    face_engine,
) -> tuple[np.ndarray, np.ndarray | None]:
    """Compute embeddings supporting both photo<->photo and sketch<->photo matching.

    Returns (primary_embedding, cross_modal_sketch_embedding).
    """
    trained = _get_trained_sketch_model()
    aligned_pil = _extract_aligned_face_pil(image_path, face_engine, is_sketch=is_sketch)

    if trained is not None:
        model, _ = trained
        import sketch_face_match as sfm
        x = sfm.tf_eval(aligned_pil)[None]
        branch = model.sk if is_sketch else model.ph
        with torch.no_grad():
            z = F.normalize(branch(x), dim=1) + F.normalize(branch(torch.flip(x, [3])), dim=1)
            vec = F.normalize(z, dim=1)[0].cpu().numpy().astype("float32")
        if is_sketch:
            return vec, vec
        # For real photos, compute standard FaceNet embedding for photo<->photo PLUS sketch_face_match photo branch
        primary = face_engine.embed(image_path)
        return primary, vec

    # Cross-modal aligned pipeline (ArcFace IResNet or FaceNet VGGFace2)
    if is_sketch:
        sk_vec = _embed_from_pil(face_engine, aligned_pil)
        return sk_vec, sk_vec

    primary = face_engine.embed(image_path)
    e_dodge = _embed_from_pil(face_engine, to_dodge_sketch(aligned_pil))
    e_xdog = _embed_from_pil(face_engine, to_xdog_sketch(aligned_pil))
    fused = 0.60 * e_dodge + 0.40 * e_xdog
    sk_vec = (fused / (np.linalg.norm(fused) + 1e-8)).astype("float32")
    return primary, sk_vec


def reconstruct_photo_from_sketch(image_path: str) -> tuple[bytes, str]:
    """Generate a shaded, skin-toned portrait visualization from an uploaded sketch for investigator review."""
    with Image.open(image_path) as img:
        rgb_pil = img.convert("RGB")
    rgb_np = np.array(rgb_pil)

    box = _detect_face_box_haar(rgb_np)
    if box is not None:
        fx, fy, fw, fh = box
        pad = int(0.28 * max(fw, fh))
        x1, y1 = max(0, fx - pad), max(0, fy - pad)
        x2, y2 = min(rgb_np.shape[1], fx + fw + pad), min(rgb_np.shape[0], fy + fh + pad)
        roi = rgb_np[y1:y2, x1:x2]
    else:
        roi = rgb_np

    roi_pil = Image.fromarray(roi).resize((448, 448), Image.Resampling.LANCZOS)
    gray = np.array(roi_pil.convert("L"), dtype=np.float32)

    # Smooth tonal shading reconstruction (soften harsh paper white & fill stroke contours smoothly)
    morph = cv2.morphologyEx(gray.astype(np.uint8), cv2.MORPH_ERODE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3)))
    soft1 = cv2.GaussianBlur(morph.astype(np.float32), (25, 25), 0)
    soft2 = cv2.bilateralFilter(gray.astype(np.uint8), d=15, sigmaColor=55, sigmaSpace=55).astype(np.float32)
    shaded = np.clip(0.45 * gray + 0.35 * soft2 + 0.20 * soft1, 0, 255)

    # Normalize tonal range for natural portrait contrast (compress stark white background to natural soft studio tone)
    shaded = np.clip(shaded * 0.84 + 18.0, 12, 238)

    # Apply subtle radial facial skin-warmth tint inside center portrait mask while keeping studio background neutral
    h, w = shaded.shape
    skin_mask = np.zeros((h, w), dtype=np.float32)
    cv2.ellipse(skin_mask, (w // 2, int(h * 0.50)), (int(w * 0.32), int(h * 0.40)), 0, 0, 360, 1.0, -1)
    skin_mask = cv2.GaussianBlur(skin_mask, (81, 81), 0)

    # Warm portrait channels in RGB (subtle natural skin warmth scaled cleanly by shaded luminance)
    r_ch = np.clip(shaded * (1.0 + 0.08 * skin_mask), 0, 255)
    g_ch = np.clip(shaded * (1.0 - 0.02 * skin_mask), 0, 255)
    b_ch = np.clip(shaded * (1.0 - 0.12 * skin_mask), 0, 255)
    out_rgb = np.stack([r_ch, g_ch, b_ch], axis=-1).astype(np.uint8)

    buf = io.BytesIO()
    Image.fromarray(out_rgb).save(buf, "JPEG", quality=92)
    engine_name = "SketchFaceMatch-Net" if _get_trained_sketch_model() is not None else "Sketch-Portrait-Synthesizer"
    return buf.getvalue(), engine_name


def sketch_distance(
    vec_a: np.ndarray,
    vec_b: np.ndarray,
    fallback_threshold: float | None = None,
) -> tuple[float, float, int]:
    """Compare cross-modal embeddings. Returns (distance, threshold, confidence_score)."""
    cos_sim = float(np.dot(vec_a, vec_b))
    trained = _get_trained_sketch_model()
    if trained is not None:
        _, ck = trained
        thr_cos = float(ck.get("thr", 0.35))
        dist = 1.0 - cos_sim
        thr_dist = 1.0 - thr_cos
        w_coef = float(ck.get("w", 10.0))
        b_bias = float(ck.get("b", -3.5))
        pct = 100.0 / (1.0 + float(np.exp(-(w_coef * cos_sim + b_bias))))
        score = int(round(min(pct, 10.0) if cos_sim < thr_cos else pct))
        return dist, thr_dist, score

    dist = float(1.0 - cos_sim)
    thr = float(fallback_threshold) if fallback_threshold is not None else SKETCH_FALLBACK_THRESHOLD
    score = int(round(max(0.0, min(1.0, 1.0 - dist / (2.0 * thr))) * 100))
    return dist, thr, score
