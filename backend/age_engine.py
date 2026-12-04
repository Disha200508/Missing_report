"""Age-progression engine for missing persons (> 5 years missing).

Uses pretrained HRFAE / RAGAN / IPCGAN models from `Age_progression/` whenever checkpoints
are available on disk, and falls back gracefully to lightweight facial aging synthesis on CPU.
"""
from __future__ import annotations

import datetime
import io
import os
import sys
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

HERE = Path(__file__).resolve().parent
REPO_ROOT = HERE.parent
AGE_PROG_ROOT = REPO_ROOT / "Age_progression"

HRFAE_CANDIDATES = [
    Path(os.environ.get("HRFAE_CKPT_PATH", "")) if os.environ.get("HRFAE_CKPT_PATH") else None,
    AGE_PROG_ROOT / "external" / "HRFAE" / "logs" / "001" / "checkpoint",
    REPO_ROOT / "hrfae_checkpoint",
]

_HRFAE_CACHE = None
_MTCNN_CACHE = None


def _get_mtcnn():
    global _MTCNN_CACHE
    if _MTCNN_CACHE is not None:
        return _MTCNN_CACHE
    try:
        from facenet_pytorch import MTCNN
        import torch
        _MTCNN_CACHE = MTCNN(keep_all=False, device=torch.device("cpu"))
        return _MTCNN_CACHE
    except Exception:
        return None


def _detect_primary_face_landmarks(orig_rgb: np.ndarray, mtcnn=None):
    """Return (bbox_xywh, landmarks_dict_or_None) using MTCNN with Haar cascade fallback."""
    oh, ow = orig_rgb.shape[:2]
    mtcnn_det = mtcnn if mtcnn is not None else _get_mtcnn()
    if mtcnn_det is not None:
        try:
            pil_in = Image.fromarray(orig_rgb)
            boxes, probs, pts = mtcnn_det.detect(pil_in, landmarks=True)
            if boxes is not None and len(boxes) > 0:
                best_idx = 0
                if probs is not None and len(probs) > 1:
                    best_idx = int(np.argmax([float(p or 0.0) * max(1.0, (b[2] - b[0]) * (b[3] - b[1])) for b, p in zip(boxes, probs)]))
                x1, y1, x2, y2 = [float(v) for v in boxes[best_idx]]
                fx0, fy0 = max(0, int(round(x1))), max(0, int(round(y1)))
                fw0, fh0 = max(24, int(round(x2 - x1))), max(24, int(round(y2 - y1)))
                lm = None
                if pts is not None and len(pts) > best_idx and pts[best_idx] is not None:
                    p5 = pts[best_idx]
                    lm = {
                        "le": (float(p5[0][0]), float(p5[0][1])),
                        "re": (float(p5[1][0]), float(p5[1][1])),
                        "nose": (float(p5[2][0]), float(p5[2][1])),
                        "lm": (float(p5[3][0]), float(p5[3][1])),
                        "rm": (float(p5[4][0]), float(p5[4][1])),
                    }
                return (fx0, fy0, fw0, fh0), lm
        except Exception:
            pass

    gray_full = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2GRAY)
    faces = ()
    try:
        xml_path = os.path.join(getattr(cv2.data, "haarcascades", ""), "haarcascade_frontalface_default.xml")
        if xml_path and os.path.isfile(xml_path):
            fc = cv2.CascadeClassifier(xml_path)
            if not fc.empty():
                faces = fc.detectMultiScale(gray_full, 1.1, 4, minSize=(32, 32))
    except Exception:
        faces = ()
    if len(faces) > 0:
        fx0, fy0, fw0, fh0 = [int(v) for v in max(faces, key=lambda b: int(b[2]) * int(b[3]))]
        return (fx0, fy0, fw0, fh0), None
    side = min(oh, ow)
    return ((ow - side) // 2, (oh - side) // 2, side, side), None


def _ist_today() -> datetime.date:
    try:
        import zoneinfo
        tz = zoneinfo.ZoneInfo(os.environ.get("TZ") or "Asia/Kolkata")
        return datetime.datetime.now(tz).date()
    except Exception:
        ist = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
        return datetime.datetime.now(ist).date()


def compute_age_metadata(
    date_missing: str | None,
    age_when_missing: int | None,
    current_age: int | None,
    today: datetime.date | None = None,
) -> dict:
    """Calculate years missing, estimated current age, and whether age progression (> 5 yrs) applies."""
    ref_today = today or _ist_today()
    years_from_date: float | None = None
    dm = (date_missing or "").strip()
    if dm:
        parsed_dt = None
        for fmt in ("%Y-%m-%d", "%Y/%m/%d", "%d-%m-%Y", "%Y-%m"):
            try:
                parsed_dt = datetime.datetime.strptime(dm, fmt).date()
                break
            except ValueError:
                pass
        if parsed_dt is None and len(dm) == 4 and dm.isdigit():
            parsed_dt = datetime.date(int(dm), 1, 1)
        if parsed_dt is not None and parsed_dt <= ref_today:
            years_from_date = round((ref_today - parsed_dt).days / 365.25, 2)

    years_from_ages: float | None = None
    if age_when_missing is not None and current_age is not None and current_age >= age_when_missing:
        years_from_ages = float(current_age - age_when_missing)

    if years_from_date is not None and years_from_ages is not None:
        years_missing = round(max(years_from_date, years_from_ages), 2)
    elif years_from_date is not None:
        years_missing = years_from_date
    elif years_from_ages is not None:
        years_missing = years_from_ages
    else:
        years_missing = 0.0

    est_curr_age = current_age
    if est_curr_age is None and age_when_missing is not None:
        est_curr_age = min(120, int(round(age_when_missing + years_missing)))

    return {
        "years_missing": years_missing,
        "estimated_current_age": est_curr_age,
        "should_age_progress": years_missing > 5.0,
    }


def _find_hrfae_checkpoint() -> Path | None:
    for cand in HRFAE_CANDIDATES:
        if cand and cand.is_file() and cand.stat().st_size > 10_000_000:
            return cand
    return None


def _run_hrfae_direct(image_path: str, est_age: int, target_age: int, ckpt_path: Path) -> bytes | None:
    """Run HRFAE Encoder/Decoder/Mod_Net on CPU at memory-safe resolution (512px, tta=1)."""
    global _HRFAE_CACHE
    try:
        if str(AGE_PROG_ROOT) not in sys.path:
            sys.path.insert(0, str(AGE_PROG_ROOT))
        import torch
        from scripts import infer as infer_mod

        try:
            torch.set_num_threads(1)
        except Exception:
            pass

        device = torch.device("cpu")
        if _HRFAE_CACHE is None:
            nets_mod = infer_mod._load_module_from_path("hrfae_nets", AGE_PROG_ROOT / "external" / "HRFAE" / "nets.py")
            state_dict = torch.load(str(ckpt_path), map_location=device, weights_only=False)
            enc = nets_mod.Encoder().to(device).eval()
            dec = nets_mod.Decoder().to(device).eval()
            mlp_style = nets_mod.Mod_Net().to(device).eval()
            enc.load_state_dict(state_dict["enc_state_dict"])
            dec.load_state_dict(state_dict["dec_state_dict"])
            mlp_style.load_state_dict(state_dict["mlp_style_state_dict"])
            _HRFAE_CACHE = (enc, dec, mlp_style, infer_mod)

        enc, dec, mlp_style, infer_mod = _HRFAE_CACHE
        image_size = 512

        with Image.open(image_path) as im:
            orig_rgb = np.array(im.convert("RGB"))

        aligned_rgb, M_inv, dst_left, dst_right = infer_mod.align_face_ffhq(orig_rgb, output_size=image_size)
        crisp_aligned = infer_mod._enhance_soft_input(aligned_rgb)
        protect, inner_face, inner_face_soft, hair_weight = infer_mod._build_hrfae_masks(
            aligned_rgb, dst_left, dst_right, image_size
        )

        clamped_est = max(20, min(70, int(est_age or 22)))
        clamped_tgt = max(20, min(70, int(target_age or 40)))
        if clamped_tgt <= clamped_est:
            clamped_tgt = min(70, clamped_est + 10)

        with torch.no_grad():
            est_style = mlp_style(torch.tensor([clamped_est], dtype=torch.long, device=device))
            tgt_style = mlp_style(torch.tensor([clamped_tgt], dtype=torch.long, device=device))
            x = infer_mod._rgb_to_hrfae_tensor(crisp_aligned, device)
            c, s1, s2 = enc(x)
            recon = dec(c, est_style, s1, s2)[0]
            aged = dec(c, tgt_style, s1, s2)[0]
            delta = (aged - recon).detach().cpu().permute(1, 2, 0).numpy().astype(np.float32)

        s = image_size / 1024.0
        d_fine = cv2.GaussianBlur(delta, (0, 0), sigmaX=max(0.5, 1.0 * s))
        d_soft = cv2.GaussianBlur(delta, (0, 0), sigmaX=max(1.0, 4.0 * s))
        w = 1.0 - protect
        delta_mix = d_fine * (1.0 - w) + d_soft * w
        strength = np.maximum(protect, 0.35)
        eff_alpha = 1.0 + 0.25 * max(0.0, min(1.0, (clamped_tgt - 35) / 30.0))

        aligned_01 = crisp_aligned.astype(np.float32) / 255.0
        aged_01 = np.clip(aligned_01 + eff_alpha * delta_mix * strength * inner_face_soft, 0.0, 1.0)
        aged_u8 = infer_mod._apply_lab_color_match(
            crisp_aligned, np.rint(aged_01 * 255.0).astype(np.uint8), inner_face, inner_face_soft
        )
        aged_u8 = infer_mod._apply_hair_graying(aged_u8, hair_weight, clamped_tgt)
        composite = infer_mod._paste_back_delta(orig_rgb, crisp_aligned, aged_u8, M_inv, image_size, upscale=1)

        out_pil = Image.fromarray(composite)
        out_pil.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        buf = io.BytesIO()
        out_pil.save(buf, "JPEG", quality=92)
        return buf.getvalue()
    except Exception as exc:
        print(f"[warn] HRFAE inference skipped ({exc}); using CV aging synthesis.")
        return None


def _run_cv_aging_synthesis(
    image_path: str,
    est_age: int,
    target_age: int,
    years_missing: float,
    gender: str | None = None,
    mtcnn=None,
) -> bytes:
    """Forensic facial age-progression synthesis on CPU when external GAN checkpoint is absent.

    Focuses cleanly on a portrait crop around the face, applies proportional craniofacial
    growth/maturation (geometric `cv2.remap` jaw/chin elongation & buccal slimming for
    youth->adult without distorting eyes/glasses, jowl/brow sculpting for adults), skin
    micro-texture, cheekbone/nasolabial/forehead creasing, subtle stubble when male>=18,
    and age-proportional graying for >= 32 yrs.
    """
    with Image.open(image_path) as im:
        im_rgb = im.convert("RGB")
        im_rgb.thumbnail((1280, 1280), Image.Resampling.LANCZOS)
        orig_rgb = np.array(im_rgb)

    oh, ow = orig_rgb.shape[:2]
    (fx0, fy0, fw0, fh0), lm = _detect_primary_face_landmarks(orig_rgb, mtcnn=mtcnn)

    # Tight, landmark-anchored head & collar portrait crop (removes distracting body/crowd background)
    if lm is not None:
        le, re = lm["le"], lm["re"]
        eye_cx = 0.5 * (le[0] + re[0])
        eye_cy = 0.5 * (le[1] + re[1])
        iod = max(12.0, float(np.hypot(re[0] - le[0], re[1] - le[1])))
        x1 = max(0, int(round(eye_cx - 1.95 * iod)))
        x2 = min(ow, int(round(eye_cx + 1.95 * iod)))
        y1 = max(0, int(round(eye_cy - 1.65 * iod)))
        y2 = min(oh, int(round(eye_cy + 2.75 * iod)))
    else:
        cx0, cy0 = fx0 + fw0 // 2, fy0 + fh0 // 2
        crop_half = max(int(fw0 * 0.78), int(fh0 * 0.72), 64)
        x1 = max(0, cx0 - crop_half)
        y1 = max(0, cy0 - int(crop_half * 0.90))
        x2 = min(ow, cx0 + crop_half)
        y2 = min(oh, cy0 + int(crop_half * 1.10))

    roi_rgb = orig_rgb[y1:y2, x1:x2]
    if roi_rgb.size == 0 or roi_rgb.shape[0] < 32 or roi_rgb.shape[1] < 32:
        roi_rgb = orig_rgb
        x1, y1 = 0, 0

    # Normalize portrait canvas to 512px max dimension; clean JPEG block artifacts on upscaled small crops
    rh0, rw0 = roi_rgb.shape[:2]
    scale = 512.0 / max(1, max(rh0, rw0))
    new_w, new_h = max(192, int(round(rw0 * scale))), max(192, int(round(rh0 * scale)))
    work = cv2.resize(roi_rgb, (new_w, new_h), interpolation=cv2.INTER_LANCZOS4)
    if scale > 1.35:
        work = cv2.bilateralFilter(work, d=7, sigmaColor=24, sigmaSpace=16)
    h, w = work.shape[:2]

    # Map face bbox & landmarks into portrait workspace coordinates
    fx = int((fx0 - x1) * scale)
    fy = int((fy0 - y1) * scale)
    fw = max(48, int(fw0 * scale))
    fh = max(48, int(fh0 * scale))
    if lm is not None:
        w_le = ((lm["le"][0] - x1) * scale, (lm["le"][1] - y1) * scale)
        w_re = ((lm["re"][0] - x1) * scale, (lm["re"][1] - y1) * scale)
        w_nose = ((lm["nose"][0] - x1) * scale, (lm["nose"][1] - y1) * scale)
        w_lm = ((lm["lm"][0] - x1) * scale, (lm["lm"][1] - y1) * scale)
        w_rm = ((lm["rm"][0] - x1) * scale, (lm["rm"][1] - y1) * scale)
    else:
        w_le = (fx + fw * 0.34, fy + fh * 0.38)
        w_re = (fx + fw * 0.66, fy + fh * 0.38)
        w_nose = (fx + fw * 0.50, fy + fh * 0.56)
        w_lm = (fx + fw * 0.36, fy + fh * 0.74)
        w_rm = (fx + fw * 0.64, fy + fh * 0.74)

    eye_cx = 0.5 * (w_le[0] + w_re[0])
    eye_cy = 0.5 * (w_le[1] + w_re[1])
    iod = max(24.0, float(np.hypot(w_re[0] - w_le[0], w_re[1] - w_le[1])))
    mouth_cy = 0.5 * (w_lm[1] + w_rm[1])

    delta_years = max(5.0, float(years_missing or max(10, target_age - est_age)))
    age_factor = min(1.0, delta_years / 25.0)
    tgt_age_eff = max(target_age, est_age + int(round(delta_years)))
    is_youth_growth = est_age < 20 and tgt_age_eff >= 15
    g_norm = (gender or "").strip().lower()
    is_male = g_norm in ("male", "m", "boy", "man")

    # 1. Landmark-anchored facial maturation warp (starts safely below eyes/glasses!)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    face_cx = eye_cx
    face_cy = mouth_cy - 0.15 * iod
    norm_x = (xx - face_cx) / max(1.0, iod * 1.15)
    norm_y = (yy - face_cy) / max(1.0, iod * 1.20)
    r2 = norm_x ** 2 + norm_y ** 2
    falloff = np.exp(-np.clip(r2, 0.0, 6.0) * 1.20)

    map_x = xx.copy()
    map_y = yy.copy()
    # Zero warp around eyes/glasses; starts gently below nose tip (yy > eye_cy + 0.55*iod)
    below_nose_w = np.clip((yy - (eye_cy + 0.45 * iod)) / max(1.0, 1.35 * iod), 0.0, 1.0) * falloff
    if is_youth_growth:
        # Proportional mandible/chin elongation & gentle jaw-angle maturation (preserves ArcFace ID)
        growth = min(1.0, (min(24, tgt_age_eff) - est_age) / 10.0)
        jaw_angle_w = np.clip((yy - (mouth_cy - 0.05 * iod)) / max(1.0, 0.90 * iod), 0.0, 1.0) * falloff
        cheek_slim_w = np.exp(-((np.abs(norm_x) - 0.72) ** 2 / 0.18 + (yy - w_nose[1]) ** 2 / max(1.0, (0.45 * iod) ** 2))) * falloff
        map_y = yy - (iod * 0.16 * growth) * below_nose_w
        map_x = xx - (norm_x * iod * 0.08 * growth) * jaw_angle_w + (norm_x * iod * 0.055 * growth) * cheek_slim_w
    if tgt_age_eff >= 32:
        sag = min(1.0, (tgt_age_eff - 28) / 35.0)
        jowl_w = np.exp(-((np.abs(norm_x) - 0.58) ** 2 / 0.20 + (yy - mouth_cy) ** 2 / max(1.0, (0.55 * iod) ** 2))) * falloff
        map_y = map_y - (iod * 0.065 * sag) * jowl_w

    aged = cv2.remap(work, map_x, map_y, interpolation=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REFLECT_101).astype(np.float32)

    # 2. Color/luminance-gated skin mask (automatically excludes hair bangs, dark brows & glasses!)
    k = max(21, (int(iod * 0.35)) | 1)
    face_oval = np.zeros((h, w), dtype=np.float32)
    cv2.ellipse(face_oval, (int(eye_cx), int(w_nose[1] + 0.10 * iod)), (int(iod * 0.96), int(iod * 1.40)), 0, 0, 360, 1.0, -1)
    face_oval = cv2.GaussianBlur(face_oval, (k, k), 0)

    ycrcb = cv2.cvtColor(np.clip(aged, 0, 255).astype(np.uint8), cv2.COLOR_RGB2YCrCb).astype(np.float32)
    sample_r = max(4, int(iod * 0.18))
    cy_s, cx_s = int(np.clip(w_nose[1], sample_r, h - sample_r - 1)), int(np.clip(w_nose[0], sample_r, w - sample_r - 1))
    med_cr = float(np.median(ycrcb[cy_s - sample_r:cy_s + sample_r + 1, cx_s - sample_r:cx_s + sample_r + 1, 1]))
    med_cb = float(np.median(ycrcb[cy_s - sample_r:cy_s + sample_r + 1, cx_s - sample_r:cx_s + sample_r + 1, 2]))
    chroma_d = np.hypot(ycrcb[..., 1] - med_cr, ycrcb[..., 2] - med_cb)
    skin_color_prob = np.clip(1.0 - (chroma_d - 16.0) / 22.0, 0.0, 1.0) * np.clip((ycrcb[..., 0] - 42.0) / 35.0, 0.0, 1.0)
    skin_color_prob = cv2.GaussianBlur(skin_color_prob, (9, 9), 0)

    feat_protect = np.zeros((h, w), dtype=np.float32)
    cv2.ellipse(feat_protect, (int(w_le[0]), int(w_le[1])), (int(iod * 0.42), int(iod * 0.25)), 0, 0, 360, 1.0, -1)
    cv2.ellipse(feat_protect, (int(w_re[0]), int(w_re[1])), (int(iod * 0.42), int(iod * 0.25)), 0, 0, 360, 1.0, -1)
    cv2.ellipse(feat_protect, (int(eye_cx), int(mouth_cy)), (int(iod * 0.40), int(iod * 0.15)), 0, 0, 360, 1.0, -1)
    feat_protect = cv2.GaussianBlur(feat_protect, (max(13, (int(iod * 0.18)) | 1), max(13, (int(iod * 0.18)) | 1)), 0)

    skin_only = np.clip(face_oval * skin_color_prob * (1.0 - 0.90 * feat_protect), 0.0, 1.0)
    skin_only_3 = skin_only[..., None]

    # Photorealistic skin mid-band contrast (zero artificial speckling or hard pen lines!)
    s_small = max(1.2, iod * 0.020)
    s_med = max(2.8, iod * 0.055)
    g_small = cv2.GaussianBlur(aged, (0, 0), sigmaX=s_small)
    g_med = cv2.GaussianBlur(aged, (0, 0), sigmaX=s_med)
    band_detail = g_small - g_med
    band_gain = (0.30 + 0.40 * age_factor) if scale <= 1.25 else (0.14 + 0.20 * age_factor)
    aged = aged + band_gain * band_detail * skin_only_3

    # Soft, organic anatomical shading zones (wide smooth Gaussian fields, ZERO sharp strokes!)
    zone_k = max(17, (int(iod * 0.26)) | 1)
    fold_zone = np.zeros((h, w), dtype=np.float32)
    for sx_n, sx_m in ((w_nose[0] - 0.30 * iod, w_lm[0] - 0.18 * iod), (w_nose[0] + 0.30 * iod, w_rm[0] + 0.18 * iod)):
        mid_x, mid_y = 0.5 * (sx_n + sx_m), 0.5 * (w_nose[1] + mouth_cy)
        cv2.ellipse(fold_zone, (int(mid_x), int(mid_y)), (max(4, int(0.08 * iod)), max(8, int(0.28 * iod))), 18 if sx_n < eye_cx else -18, 0, 360, 0.70, -1)
    if tgt_age_eff >= 28:
        cv2.ellipse(fold_zone, (int(eye_cx), int(eye_cy - 0.72 * iod)), (int(0.65 * iod), int(0.14 * iod)), 0, 0, 360, 0.45, -1)
        wave = 0.5 + 0.5 * np.sin((yy - eye_cy) * (np.pi * 2.0 / max(6.0, 0.16 * iod)))
        fh_mask = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(fh_mask, (int(eye_cx), int(eye_cy - 0.70 * iod)), (int(0.60 * iod), int(0.16 * iod)), 0, 0, 360, 1.0, -1)
        fh_mask = cv2.GaussianBlur(fh_mask, (zone_k, zone_k), 0) * skin_only
        aged = aged * (1.0 - (0.045 * age_factor) * wave[..., None] * fh_mask[..., None])

    fold_zone = cv2.GaussianBlur(fold_zone, (zone_k, zone_k), 0) * skin_only
    fold_opacity = (0.09 + 0.08 * age_factor) if tgt_age_eff >= 30 else (0.06 + 0.04 * age_factor)
    aged = aged * (1.0 - fold_opacity * fold_zone[..., None])

    # Youth -> Adult maturation cues: firmer brow definition, sculpted jawline edge, and stubble when male >= 18
    if is_youth_growth:
        brow_box = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(brow_box, (int(w_le[0]), int(w_le[1] - 0.27 * iod)), (int(0.24 * iod), int(0.08 * iod)), -4, 0, 360, 1.0, -1)
        cv2.ellipse(brow_box, (int(w_re[0]), int(w_re[1] - 0.27 * iod)), (int(0.24 * iod), int(0.08 * iod)), 4, 0, 360, 1.0, -1)
        brow_box = cv2.GaussianBlur(brow_box, (max(9, (int(iod * 0.12)) | 1), max(9, (int(iod * 0.12)) | 1)), 0)
        dark_hair_b = np.clip((115.0 - ycrcb[..., 0]) / 60.0, 0.0, 1.0)
        brow_w = (brow_box * dark_hair_b)[..., None]
        aged = aged * (1.0 - (0.16 if is_male else 0.10) * brow_w)

        jaw_contour = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(jaw_contour, (int(eye_cx - 0.72 * iod), int(mouth_cy + 0.28 * iod)), (int(0.18 * iod), int(0.42 * iod)), -24, 0, 360, 0.75, -1)
        cv2.ellipse(jaw_contour, (int(eye_cx + 0.72 * iod), int(mouth_cy + 0.28 * iod)), (int(0.18 * iod), int(0.42 * iod)), 24, 0, 360, 0.75, -1)
        jaw_contour = cv2.GaussianBlur(jaw_contour, (zone_k, zone_k), 0) * skin_only
        aged = aged * (1.0 - 0.10 * jaw_contour[..., None])

        if is_male and tgt_age_eff >= 18:
            beard_z = np.zeros((h, w), dtype=np.float32)
            cv2.ellipse(beard_z, (int(eye_cx), int(mouth_cy + 0.42 * iod)), (int(0.68 * iod), int(0.36 * iod)), 0, 0, 360, 0.85, -1)
            cv2.ellipse(beard_z, (int(eye_cx), int(0.5 * (w_nose[1] + mouth_cy) + 0.05 * iod)), (int(0.30 * iod), int(0.06 * iod)), 0, 0, 360, 0.65, -1)
            cv2.ellipse(beard_z, (int(eye_cx), int(mouth_cy)), (int(0.38 * iod), int(0.12 * iod)), 0, 0, 360, 0.0, -1)
            beard_z = cv2.GaussianBlur(beard_z, (zone_k, zone_k), 0) * skin_only
            aged = aged * (1.0 - (0.09 if tgt_age_eff < 23 else 0.12) * beard_z[..., None])

    # Mature skin tone transition (subtly reduces rosy child cheek saturation & highlight bloom)
    lab_skin = cv2.cvtColor(np.clip(aged, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
    skin_desat = 0.10 + 0.10 * age_factor
    lab_skin[..., 0] = np.clip(lab_skin[..., 0] - (3.5 + 4.0 * age_factor) * skin_only, 0, 255)
    lab_skin[..., 1] = 128.0 + (lab_skin[..., 1] - 128.0) * (1.0 - skin_desat * skin_only)
    aged = cv2.cvtColor(np.clip(np.rint(lab_skin), 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)

    # 3. Age-scaled hair crown & temple salt-and-pepper graying (when projected current age >= 32)
    if tgt_age_eff >= 32:
        hsv = cv2.cvtColor(np.clip(aged, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
        dark_hair = ((hsv[..., 2] < 95) & (hsv[..., 1] < 130)).astype(np.float32)
        temple = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(temple, (int(eye_cx - 1.15 * iod), int(eye_cy - 0.15 * iod)), (int(0.45 * iod), int(0.75 * iod)), 0, 0, 360, 1.0, -1)
        cv2.ellipse(temple, (int(eye_cx + 1.15 * iod), int(eye_cy - 0.15 * iod)), (int(0.45 * iod), int(0.75 * iod)), 0, 0, 360, 1.0, -1)
        cv2.ellipse(temple, (int(eye_cx), max(0, int(eye_cy - 1.12 * iod))), (int(1.25 * iod), int(0.55 * iod)), 0, 0, 360, 0.85, -1)
        temple = temple * np.clip(1.0 - skin_color_prob * face_oval, 0.0, 1.0)
        hair_w = cv2.GaussianBlur(dark_hair * temple, (k, k), 0)[..., None]
        gray_amt = min(0.76, 0.26 + 0.50 * min(1.0, max(0.0, (tgt_age_eff - 30) / 38.0)))
        lab = cv2.cvtColor(np.clip(aged, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        gw = (gray_amt * hair_w)[..., 0]
        lab[..., 0] = np.clip(lab[..., 0] + 72.0 * gw, 0, 240)
        lab[..., 1] = 128.0 + (lab[..., 1] - 128.0) * (1.0 - 0.80 * gw)
        lab[..., 2] = 128.0 + (lab[..., 2] - 128.0) * (1.0 - 0.80 * gw)
        aged = cv2.cvtColor(np.clip(np.rint(lab), 0, 255).astype(np.uint8), cv2.COLOR_LAB2RGB).astype(np.float32)

    out_rgb = np.clip(np.rint(aged), 0, 255).astype(np.uint8)
    out_pil = Image.fromarray(out_rgb)
    buf = io.BytesIO()
    out_pil.save(buf, "JPEG", quality=92)
    return buf.getvalue()


def generate_aged_face(
    image_path: str,
    est_age: int | None,
    target_age: int | None,
    years_missing: float = 10.0,
    gender: str | None = None,
    mtcnn=None,
) -> tuple[bytes, str]:
    """Generate an age-progressed face image via fast CPU AgeProgression-CV (or HRFAE if explicitly enabled)."""
    e_age = int(est_age) if est_age is not None else 22
    t_age = int(target_age) if target_age is not None else min(90, int(round(e_age + years_missing)))

    # HRFAE takes ~300-430s on single-thread CPU (exceeds Gunicorn timeout) & clamps to 20..70 yrs.
    if os.environ.get("ENABLE_HRFAE", "").lower() in ("1", "true", "yes") and e_age >= 18:
        ckpt = _find_hrfae_checkpoint()
        if ckpt is not None:
            hrfae_bytes = _run_hrfae_direct(image_path, e_age, t_age, ckpt)
            if hrfae_bytes is not None:
                return hrfae_bytes, "HRFAE"

    try:
        return _run_cv_aging_synthesis(image_path, e_age, t_age, years_missing, gender=gender, mtcnn=mtcnn), "AgeProgression-CV"
    except Exception as exc:
        print(f"[warn] CV aging synthesis failed ({exc}); using PIL mature fallback.")
        from PIL import ImageEnhance
        with Image.open(image_path) as im:
            out_pil = im.convert("RGB")
            out_pil.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
            out_pil = ImageEnhance.Contrast(out_pil).enhance(1.08)
            out_pil = ImageEnhance.Sharpness(out_pil).enhance(1.22)
            out_pil = ImageEnhance.Color(out_pil).enhance(0.92)
            buf = io.BytesIO()
            out_pil.save(buf, "JPEG", quality=92)
            return buf.getvalue(), "AgeProgression-PIL"
