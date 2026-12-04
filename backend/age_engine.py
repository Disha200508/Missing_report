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


def _run_cv_aging_synthesis(image_path: str, est_age: int, target_age: int, years_missing: float) -> bytes:
    """Lightweight CPU facial aging synthesis when external HRFAE checkpoint is not mounted.

    Applies proportional skin texture maturity, subtle under-eye/nasolabial shading, and
    temple/hairline graying scaled to (years_missing, target_age).
    """
    with Image.open(image_path) as im:
        im_rgb = im.convert("RGB")
        im_rgb.thumbnail((1024, 1024), Image.Resampling.LANCZOS)
        orig_rgb = np.array(im_rgb)

    h, w = orig_rgb.shape[:2]
    gray = cv2.cvtColor(orig_rgb, cv2.COLOR_RGB2GRAY)
    faces = ()
    try:
        xml_path = os.path.join(getattr(cv2.data, "haarcascades", ""), "haarcascade_frontalface_default.xml")
        if xml_path and os.path.isfile(xml_path):
            fc = cv2.CascadeClassifier(xml_path)
            if not fc.empty():
                faces = fc.detectMultiScale(gray, 1.1, 4, minSize=(36, 36))
    except Exception:
        faces = ()
    if len(faces) > 0:
        fx, fy, fw, fh = [int(v) for v in max(faces, key=lambda b: int(b[2]) * int(b[3]))]
    else:
        side = min(h, w)
        fx, fy, fw, fh = (w - side) // 2, (h - side) // 2, side, side

    delta_years = max(5.0, float(years_missing or max(10, target_age - est_age)))
    age_factor = min(1.0, delta_years / 25.0)
    tgt_age_eff = max(target_age, est_age + int(round(delta_years)))

    # 1. Subtle facial micro-detail & forehead/nasolabial aging shading inside face ROI
    blur = cv2.GaussianBlur(orig_rgb.astype(np.float32), (0, 0), sigmaX=max(1.2, fw * 0.008))
    detail = orig_rgb.astype(np.float32) - blur
    face_mask = np.zeros((h, w), dtype=np.float32)
    cv2.ellipse(face_mask, (fx + fw // 2, fy + int(fh * 0.52)), (int(fw * 0.44), int(fh * 0.52)), 0, 0, 360, 1.0, -1)
    k = max(21, (min(fw, fh) // 6) | 1)
    face_mask = cv2.GaussianBlur(face_mask, (k, k), 0)[..., None]

    # Gentle nasolabial & under-eye crease shading
    crease_mask = np.zeros((h, w), dtype=np.float32)
    cv2.ellipse(crease_mask, (fx + int(fw * 0.34), fy + int(fh * 0.46)), (max(4, int(fw * 0.09)), max(3, int(fh * 0.03))), 0, 0, 360, 0.55, -1)
    cv2.ellipse(crease_mask, (fx + int(fw * 0.66), fy + int(fh * 0.46)), (max(4, int(fw * 0.09)), max(3, int(fh * 0.03))), 0, 0, 360, 0.55, -1)
    cv2.line(crease_mask, (fx + int(fw * 0.36), fy + int(fh * 0.56)), (fx + int(fw * 0.28), fy + int(fh * 0.76)), 0.7, max(2, fw // 45))
    cv2.line(crease_mask, (fx + int(fw * 0.64), fy + int(fh * 0.56)), (fx + int(fw * 0.72), fy + int(fh * 0.76)), 0.7, max(2, fw // 45))
    crease_mask = cv2.GaussianBlur(crease_mask, (k, k), 0)[..., None]

    aged = orig_rgb.astype(np.float32)
    # Child-to-adult / longer-duration maturation: subtle cheekbone/jaw/brow contour sculpting
    aged = aged + (0.35 + 0.48 * age_factor) * detail * face_mask
    aged = aged * (1.0 - (0.08 + 0.09 * age_factor) * crease_mask)
    if est_age < 18 and tgt_age_eff >= 17:
        jaw_mask = np.zeros((h, w), dtype=np.float32)
        cv2.line(jaw_mask, (fx + int(fw * 0.22), fy + int(fh * 0.66)), (fx + int(fw * 0.42), fy + int(fh * 0.90)), 0.7, max(3, fw // 24))
        cv2.line(jaw_mask, (fx + int(fw * 0.78), fy + int(fh * 0.66)), (fx + int(fw * 0.58), fy + int(fh * 0.90)), 0.7, max(3, fw // 24))
        cv2.ellipse(jaw_mask, (fx + int(fw * 0.30), fy + int(fh * 0.56)), (max(4, int(fw * 0.11)), max(3, int(fh * 0.06))), 0, 0, 360, 0.45, -1)
        cv2.ellipse(jaw_mask, (fx + int(fw * 0.70), fy + int(fh * 0.56)), (max(4, int(fw * 0.11)), max(3, int(fh * 0.06))), 0, 0, 360, 0.45, -1)
        jaw_mask = cv2.GaussianBlur(jaw_mask, (k, k), 0)[..., None]
        aged = aged * (1.0 - 0.12 * jaw_mask)

    # 2. Age-scaled temple / hairline graying (when projected current age >= 35 or missing >= 10 yrs)
    if tgt_age_eff >= 35 or delta_years >= 10:
        hsv = cv2.cvtColor(np.clip(aged, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
        dark_hair = (hsv[..., 2] < 105).astype(np.float32)
        temple = np.zeros((h, w), dtype=np.float32)
        cv2.ellipse(temple, (fx + int(fw * 0.14), max(0, fy + int(fh * 0.22))), (max(6, int(fw * 0.22)), max(6, int(fh * 0.28))), 0, 0, 360, 1.0, -1)
        cv2.ellipse(temple, (min(w - 1, fx + int(fw * 0.86)), max(0, fy + int(fh * 0.22))), (max(6, int(fw * 0.22)), max(6, int(fh * 0.28))), 0, 0, 360, 1.0, -1)
        cv2.ellipse(temple, (fx + fw // 2, max(0, fy - int(fh * 0.05))), (max(8, int(fw * 0.42)), max(6, int(fh * 0.18))), 0, 0, 360, 0.85, -1)
        hair_w = cv2.GaussianBlur(dark_hair * temple, (k, k), 0)[..., None]
        gray_amt = min(0.58, 0.18 + 0.40 * age_factor)
        lab = cv2.cvtColor(np.clip(aged, 0, 255).astype(np.uint8), cv2.COLOR_RGB2LAB).astype(np.float32)
        gw = (gray_amt * hair_w)[..., 0]
        lab[..., 0] = np.clip(lab[..., 0] + 52.0 * gw, 0, 232)
        lab[..., 1] = 128.0 + (lab[..., 1] - 128.0) * (1.0 - 0.7 * gw)
        lab[..., 2] = 128.0 + (lab[..., 2] - 128.0) * (1.0 - 0.7 * gw)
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
) -> tuple[bytes, str]:
    """Generate an age-progressed face image using HRFAE (if checkpoint present) or CV aging synthesis."""
    e_age = int(est_age) if est_age is not None else 22
    t_age = int(target_age) if target_age is not None else min(90, int(round(e_age + years_missing)))

    ckpt = _find_hrfae_checkpoint()
    if ckpt is not None:
        hrfae_bytes = _run_hrfae_direct(image_path, e_age, t_age, ckpt)
        if hrfae_bytes is not None:
            return hrfae_bytes, "HRFAE"

    try:
        return _run_cv_aging_synthesis(image_path, e_age, t_age, years_missing), "AgeProgression-CV"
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
