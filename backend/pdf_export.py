"""Generate a clean, multi-page A4 PDF dossier for an Admin Match Investigation Report using Pillow."""
import io
import os
import math
import datetime
from PIL import Image, ImageDraw, ImageFont

PAGE_W = 1240  # A4 portrait at 150 DPI
PAGE_H = 1754
MARGIN = 64
CONTENT_W = PAGE_W - 2 * MARGIN

NAVY = (20, 58, 105)
BRAND = (29, 78, 137)
ACCENT = (232, 116, 59)
INK = (21, 35, 59)
MUTED = (93, 107, 130)
LINE = (220, 214, 202)
BG_SOFT = (247, 244, 238)
OK_COLOR = (46, 139, 87)
WARN_COLOR = (183, 121, 31)
BAD_COLOR = (192, 57, 43)


def _find_font(size: int, bold: bool = False):
    candidates = (
        [
            r"C:\Windows\Fonts\arialbd.ttf",
            r"C:\Windows\Fonts\calibrib.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
        ]
        if bold
        else [
            r"C:\Windows\Fonts\arial.ttf",
            r"C:\Windows\Fonts\calibri.ttf",
            "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
            "/usr/share/fonts/truetype/liberation/LiberationSans-Regular.ttf",
        ]
    )
    for path in candidates:
        if os.path.isfile(path):
            try:
                return ImageFont.truetype(path, size=size)
            except Exception:
                pass
    try:
        return ImageFont.load_default(size=size)
    except TypeError:
        return ImageFont.load_default()


def _safe_text(val) -> str:
    return str(val if val not in (None, "") else "-")


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font, max_width: int) -> list[str]:
    words = str(text or "").split()
    if not words:
        return ["-"]
    lines = []
    cur = words[0]
    for w in words[1:]:
        candidate = f"{cur} {w}"
        if draw.textlength(candidate, font=font) <= max_width:
            cur = candidate
        else:
            lines.append(cur)
            cur = w
    lines.append(cur)
    return lines


def _fit_photo(photo_bytes: bytes | None, box_w: int, box_h: int) -> Image.Image:
    canvas = Image.new("RGB", (box_w, box_h), (236, 240, 245))
    if not photo_bytes:
        d = ImageDraw.Draw(canvas)
        f = _find_font(18)
        d.text((box_w // 2 - 55, box_h // 2 - 10), "No Photo", fill=MUTED, font=f)
        return canvas
    try:
        im = Image.open(io.BytesIO(photo_bytes)).convert("RGB")
        im.thumbnail((box_w - 8, box_h - 8), Image.Resampling.LANCZOS)
        ox = (box_w - im.width) // 2
        oy = (box_h - im.height) // 2
        canvas.paste(im, (ox, oy))
    except Exception:
        pass
    return canvas


def haversine_km(lat1, lon1, lat2, lon2) -> float | None:
    try:
        la1, lo1, la2, lo2 = float(lat1), float(lon1), float(lat2), float(lon2)
        r = 6371.0
        p1, p2 = math.radians(la1), math.radians(la2)
        dp = math.radians(la2 - la1)
        dl = math.radians(lo2 - lo1)
        a = math.sin(dp / 2) ** 2 + math.cos(p1) * math.cos(p2) * math.sin(dl / 2) ** 2
        return round(2 * r * math.atan2(math.sqrt(a), math.sqrt(1 - a)), 2)
    except Exception:
        return None


def build_match_report_pdf(
    match_doc: dict,
    case_doc: dict | None,
    sighting_doc: dict | None,
    history_rows: list[dict],
    notif_rows: list[dict],
    case_photo_bytes: bytes | None,
    sighting_photo_bytes: bytes | None,
    generated_at: str,
    aged_photo_bytes: bytes | None = None,
    case_reconstructed_bytes: bytes | None = None,
    sighting_reconstructed_bytes: bytes | None = None,
) -> bytes:
    f_title = _find_font(32, bold=True)
    f_h2 = _find_font(22, bold=True)
    f_bold = _find_font(17, bold=True)
    f_body = _find_font(16, bold=False)
    f_small = _find_font(14, bold=False)
    f_score = _find_font(36, bold=True)

    pages: list[Image.Image] = []

    def new_page():
        page = Image.new("RGB", (PAGE_W, PAGE_H), (255, 255, 255))
        draw = ImageDraw.Draw(page)
        return page, draw

    def add_footer(draw: ImageDraw.ImageDraw, page_num: int):
        draw.line([(MARGIN, PAGE_H - 72), (PAGE_W - MARGIN, PAGE_H - 72)], fill=LINE, width=2)
        draw.text(
            (MARGIN, PAGE_H - 54),
            f"MPIS Confidential Investigation Report  |  Generated: {generated_at} IST",
            fill=MUTED,
            font=f_small,
        )
        draw.text((PAGE_W - MARGIN - 80, PAGE_H - 54), f"Page {page_num}", fill=MUTED, font=f_small)

    page, draw = new_page()

    # Header Banner
    draw.rectangle([(0, 0), (PAGE_W, 148)], fill=NAVY)
    draw.ellipse([(MARGIN, 42), (MARGIN + 22, 64)], fill=ACCENT)
    draw.text((MARGIN + 34, 34), "MPIS — Official Match Investigation Report", fill=(255, 255, 255), font=f_title)
    m_status = _safe_text(match_doc.get("status", "pending")).upper()
    draw.text(
        (MARGIN + 34, 86),
        f"Match Report #{match_doc.get('id')}   |   Status: {m_status}   |   Detected: {_safe_text(match_doc.get('created_at'))}",
        fill=(215, 228, 245),
        font=f_body,
    )

    # Score Summary Card
    y = 174
    score_val = int(match_doc.get("score") or 0)
    dist_val = float(match_doc.get("distance") or 0.0)
    score_color = OK_COLOR if score_val >= 75 else (WARN_COLOR if score_val >= 50 else BAD_COLOR)
    draw.rounded_rectangle([(MARGIN, y), (PAGE_W - MARGIN, y + 106)], radius=14, fill=BG_SOFT, outline=LINE, width=2)
    draw.text((MARGIN + 24, y + 18), f"{score_val}% MATCH", fill=score_color, font=f_score)
    draw.text((MARGIN + 24, y + 66), f"Cosine Distance: {dist_val:.4f}", fill=MUTED, font=f_body)

    reviewed_by = match_doc.get("reviewed_by")
    review_line = f"Reviewed by {reviewed_by} on {match_doc.get('reviewed_at')}" if reviewed_by else "Awaiting final review"
    dist_km = None
    if case_doc and sighting_doc:
        dist_km = haversine_km(
            case_doc.get("latitude"),
            case_doc.get("longitude"),
            sighting_doc.get("latitude"),
            sighting_doc.get("longitude"),
        )
    right_x = PAGE_W // 2 + 20
    draw.text((right_x, y + 18), f"Review: {review_line}", fill=INK, font=f_body)
    via_val = _safe_text(match_doc.get("matched_via") or "direct")
    if match_doc.get("aged_score") is not None:
        via_val += f"  |  Aged Verify: {match_doc['aged_score']}% (dist {float(match_doc['aged_distance']):.4f})"
    draw.text((right_x, y + 46), f"Match Channel: {via_val}", fill=MUTED, font=f_small)
    if dist_km is not None:
        draw.text((right_x, y + 72), f"GPS Distance Between Locations: {dist_km} km", fill=BRAND, font=f_bold)

    # Side-by-Side Photos & Structured Metadata
    y = 304
    col_w = (CONTENT_W - 28) // 2
    photo_h = 330

    c_code = _safe_text((case_doc or {}).get("code") or f"#{match_doc.get('case_id')}")
    s_code = _safe_text((sighting_doc or {}).get("code") or f"#{match_doc.get('sighting_id')}")

    # Left Column: Missing Person
    draw.text((MARGIN, y), f"Missing Person ({c_code})", fill=BRAND, font=f_h2)
    c_img = _fit_photo(case_photo_bytes, col_w, photo_h)
    page.paste(c_img, (MARGIN, y + 36))
    draw.rectangle([(MARGIN, y + 36), (MARGIN + col_w, y + 36 + photo_h)], outline=LINE, width=2)

    # Right Column: Sighting
    rx = MARGIN + col_w + 28
    draw.text((rx, y), f"Reported Sighting ({s_code})", fill=BRAND, font=f_h2)
    s_img = _fit_photo(sighting_photo_bytes, col_w, photo_h)
    page.paste(s_img, (rx, y + 36))
    draw.rectangle([(rx, y + 36), (rx + col_w, y + 36 + photo_h)], outline=LINE, width=2)

    # Details Block
    y = y + 36 + photo_h + 24
    c_age_str = f"{_safe_text((case_doc or {}).get('age'))} yrs"
    if (case_doc or {}).get("current_age") is not None:
        c_age_str += f" (Est. Now: {case_doc['current_age']} yrs)"
    c_missing_str = _safe_text((case_doc or {}).get("date_missing"))
    if (case_doc or {}).get("years_missing") is not None:
        c_missing_str += f" ({case_doc['years_missing']} yrs missing)"
    c_rows = [
        ("Full Name", _safe_text((case_doc or {}).get("name"))),
        ("Age / Gender", f"{c_age_str} / {_safe_text((case_doc or {}).get('gender'))}"),
        ("Date Missing", c_missing_str),
        ("Last Seen", _safe_text((case_doc or {}).get("last_seen_location"))),
        ("Marks / Clothes", _safe_text((case_doc or {}).get("marks"))),
        ("Sketch Input", "Yes" if (case_doc or {}).get("is_sketch") else "No"),
        ("Contact Name", _safe_text((case_doc or {}).get("contact_name"))),
        ("Phone", _safe_text((case_doc or {}).get("contact_phone"))),
        ("Email", _safe_text((case_doc or {}).get("contact_email"))),
        ("Alert Lang", "Hindi (hi)" if (case_doc or {}).get("preferred_language") == "hi" else "English (en)"),
    ]
    if case_doc and case_doc.get("latitude") is not None:
        c_rows.append(("GPS Coords", f"{case_doc.get('latitude')}, {case_doc.get('longitude')}"))

    s_rows = [
        ("Sighting ID", s_code),
        ("Location Seen", _safe_text((sighting_doc or {}).get("location"))),
        ("Description", _safe_text((sighting_doc or {}).get("description"))),
        ("Sketch Input", "Yes" if (sighting_doc or {}).get("is_sketch") else "No"),
        ("Reporter", _safe_text((sighting_doc or {}).get("reporter_name"))),
        ("Reporter Contact", _safe_text((sighting_doc or {}).get("reporter_contact"))),
        ("Reported At", _safe_text((sighting_doc or {}).get("created_at"))),
    ]
    if sighting_doc and sighting_doc.get("latitude") is not None:
        s_rows.append(("GPS Coords", f"{sighting_doc.get('latitude')}, {sighting_doc.get('longitude')}"))

    def draw_kv_block(x_start: int, y_start: int, rows: list[tuple[str, str]]) -> int:
        cy = y_start
        for k, v in rows:
            draw.text((x_start, cy), f"{k}:", fill=INK, font=f_bold)
            label_w = 150
            wrapped = _wrap_text(draw, v, f_body, col_w - label_w)
            for idx, line in enumerate(wrapped):
                draw.text((x_start + label_w, cy + idx * 24), line, fill=MUTED, font=f_body)
            cy += max(28, len(wrapped) * 24 + 6)
        return cy

    end_ly = draw_kv_block(MARGIN, y, c_rows)
    end_ry = draw_kv_block(rx, y, s_rows)
    y = max(end_ly, end_ry) + 28

    def ensure_space(needed: int):
        nonlocal page, draw, y
        if y + needed > PAGE_H - 96:
            add_footer(draw, len(pages) + 1)
            pages.append(page)
            page, draw = new_page()
            y = 64

    # Investigator-Only AI Generated Images (Age Progression / Sketch Reconstruction)
    ai_panels = []
    if aged_photo_bytes:
        yrs = (case_doc or {}).get("years_missing")
        tgt_age = (case_doc or {}).get("aged_target_age") or (case_doc or {}).get("current_age")
        cap = f"Age-Progressed ({yrs} yrs missing" + (f", ~{tgt_age} yrs)" if tgt_age is not None else ")")
        ai_panels.append((cap, aged_photo_bytes))
    if case_reconstructed_bytes:
        ai_panels.append((f"Case Sketch Reconstruction ({c_code})", case_reconstructed_bytes))
    if sighting_reconstructed_bytes:
        ai_panels.append((f"Sighting Sketch Reconstruction ({s_code})", sighting_reconstructed_bytes))

    if ai_panels:
        ensure_space(360)
        draw.text((MARGIN, y), "Investigator-Only AI Generated Visuals", fill=NAVY, font=f_h2)
        y += 34
        draw.line([(MARGIN, y), (PAGE_W - MARGIN, y)], fill=LINE, width=2)
        y += 14
        panel_w = min(col_w, (CONTENT_W - 24 * (len(ai_panels) - 1)) // max(1, len(ai_panels)))
        panel_h = 250
        for idx, (cap, img_bytes) in enumerate(ai_panels[:3]):
            px = MARGIN + idx * (panel_w + 24)
            draw.text((px, y), cap, fill=BRAND, font=f_bold)
            ai_img = _fit_photo(img_bytes, panel_w, panel_h)
            page.paste(ai_img, (px, y + 28))
            draw.rectangle([(px, y + 28), (px + panel_w, y + 28 + panel_h)], outline=LINE, width=2)
        y += 28 + panel_h + 28

    # Case Timeline
    ensure_space(120)
    draw.text((MARGIN, y), "Case Activity Timeline", fill=NAVY, font=f_h2)
    y += 34
    draw.line([(MARGIN, y), (PAGE_W - MARGIN, y)], fill=LINE, width=2)
    y += 14
    if history_rows:
        for h in history_rows:
            ensure_space(56)
            evt = _safe_text(h.get("event"))
            meta = f"{_safe_text(h.get('actor'))}  |  {_safe_text(h.get('created_at'))}"
            wrapped = _wrap_text(draw, f"- {evt}", f_body, CONTENT_W - 20)
            for i, line in enumerate(wrapped):
                draw.text((MARGIN + 10, y + i * 22), line, fill=INK, font=f_body)
            y += len(wrapped) * 22 + 2
            draw.text((MARGIN + 24, y), meta, fill=MUTED, font=f_small)
            y += 26
    else:
        draw.text((MARGIN + 10, y), "No timeline events recorded.", fill=MUTED, font=f_body)
        y += 32

    y += 18
    # Notifications Log
    ensure_space(120)
    draw.text((MARGIN, y), "Family Notifications Dispatched", fill=NAVY, font=f_h2)
    y += 34
    draw.line([(MARGIN, y), (PAGE_W - MARGIN, y)], fill=LINE, width=2)
    y += 14
    if notif_rows:
        for n in notif_rows:
            ensure_space(74)
            head = f"[{_safe_text(n.get('channel'))}] -> {_safe_text(n.get('recipient'))}  |  Status: {_safe_text(n.get('status')).upper()}  |  {_safe_text(n.get('created_at'))}"
            draw.text((MARGIN + 10, y), head, fill=BRAND, font=f_bold)
            y += 24
            wrapped = _wrap_text(draw, _safe_text(n.get("message")), f_body, CONTENT_W - 24)
            for line in wrapped:
                draw.text((MARGIN + 16, y), line, fill=INK, font=f_body)
                y += 22
            if n.get("error"):
                err_lines = _wrap_text(draw, f"Note: {n.get('error')}", f_small, CONTENT_W - 24)
                for eline in err_lines:
                    draw.text((MARGIN + 16, y), eline, fill=BAD_COLOR, font=f_small)
                    y += 20
            y += 12
    else:
        draw.text((MARGIN + 10, y), "No family notifications sent yet.", fill=MUTED, font=f_body)
        y += 32

    add_footer(draw, len(pages) + 1)
    pages.append(page)

    buf = io.BytesIO()
    pages[0].save(buf, format="PDF", resolution=150.0, save_all=True, append_images=pages[1:])
    return buf.getvalue()


def build_records_table_pdf(
    title: str,
    columns: list[tuple[str, str]],
    rows: list[dict],
    generated_at: str,
) -> bytes:
    """Render selected Cases or Sightings rows & columns into a clean Landscape A4 PDF table."""
    L_W, L_H = PAGE_H, PAGE_W  # 1754 x 1240 landscape
    m_x, m_y = 56, 56
    usable_w = L_W - 2 * m_x

    f_title = _find_font(28, bold=True)
    f_hdr = _find_font(15, bold=True)
    f_cell = _find_font(14, bold=False)
    f_small = _find_font(13, bold=False)

    cols = columns or [("code", "ID")]
    col_w = max(80, usable_w // len(cols))

    pages: list[Image.Image] = []

    def new_land_page():
        pg = Image.new("RGB", (L_W, L_H), (255, 255, 255))
        dr = ImageDraw.Draw(pg)
        dr.rectangle([(0, 0), (L_W, 92)], fill=NAVY)
        dr.text((m_x, 26), title, fill=(255, 255, 255), font=f_title)
        dr.text((L_W - m_x - 360, 34), f"Records: {len(rows)}  |  {generated_at} IST", fill=(215, 228, 245), font=f_small)
        return pg, dr

    def draw_table_header(dr: ImageDraw.ImageDraw, y_pos: int) -> int:
        dr.rectangle([(m_x, y_pos), (m_x + col_w * len(cols), y_pos + 38)], fill=BG_SOFT, outline=LINE, width=1)
        for idx, (_, label) in enumerate(cols):
            cx = m_x + idx * col_w + 8
            short_lbl = label[:22] + ("…" if len(label) > 22 else "")
            dr.text((cx, y_pos + 10), short_lbl, fill=INK, font=f_hdr)
        return y_pos + 38

    def finish_page(pg: Image.Image, dr: ImageDraw.ImageDraw, pnum: int):
        dr.line([(m_x, L_H - 54), (L_W - m_x, L_H - 54)], fill=LINE, width=1)
        dr.text((m_x, L_H - 40), "MPIS · Code4Cause · Exported Records", fill=MUTED, font=f_small)
        dr.text((L_W - m_x - 75, L_H - 40), f"Page {pnum}", fill=MUTED, font=f_small)
        pages.append(pg)

    page, draw = new_land_page()
    y = draw_table_header(draw, 114)

    if not rows:
        draw.text((m_x + 12, y + 20), "No matching records selected.", fill=MUTED, font=f_cell)
    else:
        for r_idx, row in enumerate(rows):
            cell_lines = []
            max_lines = 1
            for key, _ in cols:
                wrapped = _wrap_text(draw, _safe_text(row.get(key)), f_cell, col_w - 16)[:4]
                cell_lines.append(wrapped)
                if len(wrapped) > max_lines:
                    max_lines = len(wrapped)
            row_h = max(34, max_lines * 20 + 14)

            if y + row_h > L_H - 72:
                finish_page(page, draw, len(pages) + 1)
                page, draw = new_land_page()
                y = draw_table_header(draw, 114)

            fill_col = (250, 249, 246) if r_idx % 2 == 1 else (255, 255, 255)
            draw.rectangle([(m_x, y), (m_x + col_w * len(cols), y + row_h)], fill=fill_col, outline=LINE, width=1)
            for c_idx, lines_list in enumerate(cell_lines):
                cx = m_x + c_idx * col_w + 8
                for l_idx, txt_line in enumerate(lines_list):
                    draw.text((cx, y + 7 + l_idx * 20), txt_line, fill=INK, font=f_cell)
            y += row_h

    finish_page(page, draw, len(pages) + 1)
    buf = io.BytesIO()
    pages[0].save(buf, format="PDF", resolution=150.0, save_all=True, append_images=pages[1:])
    return buf.getvalue()
