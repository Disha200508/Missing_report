"""
Missing Person Identification System (MPIS) - Flask backend with MongoDB.
Run:  python app.py      then open  http://localhost:5000
Env:  MONGO_URI (default: mongodb://localhost:27017), MONGO_DB (default: mpis)
"""
import os, re, json, uuid, datetime, traceback, logging
from functools import wraps

import numpy as np
from bson.binary import Binary
from flask import Flask, Response, request, jsonify, session, send_from_directory
from werkzeug.exceptions import HTTPException
from werkzeug.middleware.proxy_fix import ProxyFix
from werkzeug.security import check_password_hash
from PIL import Image
try:
    import pillow_heif
    pillow_heif.register_heif_opener()
except Exception:
    pass
from pymongo.errors import DuplicateKeyError, PyMongoError

try:
    from dotenv import load_dotenv
    load_dotenv(os.path.join(os.path.dirname(os.path.abspath(__file__)), ".env"))
except ImportError:
    pass

from mongo_store import get_mongo_db, init_mongo, next_id, clean_doc, format_code
from notifier import (
    send_sms,
    send_whatsapp,
    send_email,
    is_twilio_whatsapp_configured,
    is_fast2sms_configured,
)
from pdf_export import build_match_report_pdf, build_records_table_pdf, haversine_km
from age_engine import compute_age_metadata, generate_aged_face
from sketch_engine import (
    detect_if_sketch,
    embed_sketch_and_photo,
    reconstruct_photo_from_sketch,
    sketch_distance,
)

HERE = os.path.dirname(os.path.abspath(__file__))
UPLOAD_DIR = os.path.join(HERE, "uploads")
DATA_DIR = os.environ.get("DATA_DIR") or os.path.join(HERE, "data")
MISSING_DIR = os.path.join(DATA_DIR, "missing_persons")
SIGHTING_DIR = os.path.join(DATA_DIR, "sightings")
AGED_DIR = os.path.join(DATA_DIR, "aged")
RECONSTRUCTED_DIR = os.path.join(DATA_DIR, "reconstructed")
SQLITE_PATH = os.path.join(HERE, "mpis.db")
FRONTEND_DIR = os.path.join(HERE, "..", "frontend")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(MISSING_DIR, exist_ok=True)
os.makedirs(SIGHTING_DIR, exist_ok=True)
os.makedirs(AGED_DIR, exist_ok=True)
os.makedirs(RECONSTRUCTED_DIR, exist_ok=True)

app = Flask(__name__, static_folder=FRONTEND_DIR, static_url_path="")
app.wsgi_app = ProxyFix(app.wsgi_app, x_for=1, x_proto=1, x_host=1)
app.config["MAX_CONTENT_LENGTH"] = 10 * 1024 * 1024
app.config["SESSION_COOKIE_HTTPONLY"] = True
app.config["SESSION_COOKIE_SAMESITE"] = "Lax"
app.config["SESSION_COOKIE_SECURE"] = os.environ.get("COOKIE_SECURE", "").lower() in ("1", "true", "yes")
app.config["SEND_FILE_MAX_AGE_DEFAULT"] = 0
app.secret_key = os.environ.get("SECRET_KEY", "change-this-secret-in-production")

CASE_STATUSES = ["Active", "Under Investigation", "Probable Match Found", "Verified", "Closed"]
ALLOWED_EXT = {
    "jpg", "jpeg", "png", "webp", "bmp", "tiff", "tif", "gif",
    "jfif", "avif", "heic", "heif", "ico", "dib", "ppm", "pgm", "pbm", "pnm", "tga"
}

# ---------------------------------------------------------------- face engine (lazy)
engine = None
def get_engine():
    global engine
    if engine is None:
        from face_engine import FaceEngine
        engine = FaceEngine()
    return engine

# ---------------------------------------------------------------- database (MongoDB)
_initialized = False

def db():
    global _initialized
    if not _initialized:
        init_db()
    return get_mongo_db()

def init_db():
    global _initialized
    init_mongo(SQLITE_PATH)
    _initialized = True

def now():
    try:
        import zoneinfo
        tz = zoneinfo.ZoneInfo(os.environ.get("TZ") or "Asia/Kolkata")
        return datetime.datetime.now(tz).strftime("%Y-%m-%d %H:%M:%S")
    except Exception:
        ist = datetime.timezone(datetime.timedelta(hours=5, minutes=30))
        return datetime.datetime.now(ist).strftime("%Y-%m-%d %H:%M:%S")

def log(case_id, event, actor="system"):
    d = db()
    d.history.insert_one({
        "id": next_id(d, "history"),
        "case_id": int(case_id),
        "event": event,
        "actor": actor,
        "created_at": now(),
    })

# ---------------------------------------------------------------- helpers
def err(msg, code=400):
    return jsonify({"error": msg}), code

def admin_required(f):
    @wraps(f)
    def wrapper(*a, **kw):
        if session.get("user") is None:
            return err("Login required", 401)
        return f(*a, **kw)
    return wrapper

def clean(v, n=300):
    return (v or "").strip()[:n]

def normalize_lang(v):
    s = (v or "").strip().lower()
    return "hi" if s.startswith("hi") else "en"

def _mask_phone(phone: str) -> str:
    digits = re.sub(r"\D", "", phone or "")
    if not digits:
        return ""
    if len(digits) <= 4:
        return "*" * len(digits)
    return "*" * (len(digits) - 4) + digits[-4:]

def _mask_email(email: str) -> str:
    em = (email or "").strip()
    if "@" not in em:
        return ""
    local, domain = em.split("@", 1)
    prefix = local[:2] if len(local) >= 2 else local[:1]
    return f"{prefix}***@{domain}"

def _verify_case_owner(case_doc: dict, token: str = "", verify: str = "") -> bool:
    if not case_doc:
        return False
    tok = (token or "").strip()
    if tok and case_doc.get("poster_token") and tok == case_doc.get("poster_token"):
        return True
    ver = (verify or "").strip()
    if not ver:
        return False
    reg_email = (case_doc.get("contact_email") or "").strip().lower()
    if reg_email and ver.lower() == reg_email:
        return True
    reg_digits = re.sub(r"\D", "", case_doc.get("contact_phone") or "")
    ver_digits = re.sub(r"\D", "", ver)
    if reg_digits and len(ver_digits) >= 4:
        if ver_digits == reg_digits or (len(ver_digits) == 4 and reg_digits.endswith(ver_digits)):
            return True
        if len(reg_digits) >= 10 and len(ver_digits) >= 10 and reg_digits[-10:] == ver_digits[-10:]:
            return True
    return False

def send_registration_email(case_doc: dict) -> tuple[str, str | None]:
    email = (case_doc.get("contact_email") or "").strip()
    if not email:
        return "not_provided", None
    c_code = case_doc.get("code") or f"#{case_doc['id']}"
    name = case_doc.get("name") or "Missing Person"
    contact = case_doc.get("contact_name") or ("परिवार" if normalize_lang(case_doc.get("preferred_language")) == "hi" else "Family")
    track_url = f"https://missing-report.onrender.com/#/track?id={c_code}"
    pref = normalize_lang(case_doc.get("preferred_language"))

    if pref == "hi":
        subject = f"MPIS पंजीकरण पुष्टि: केस आईडी {c_code} ({name})"
        body = (
            f"नमस्ते {contact},\n\n"
            f"लापता व्यक्ति की रिपोर्ट सफलतापूर्वक दर्ज हो गई है।\n\n"
            f"• केस आईडी (Tracking ID): {c_code}\n"
            f"• व्यक्ति का नाम: {name}\n"
            f"• दर्ज समय: {case_doc.get('created_at')} IST\n"
            f"• लाइव स्थिति ट्रैक करें: {track_url}\n\n"
            f"आगे के आवश्यक कदम जो आप अभी कर सकते हैं:\n"
            f"1. केस आईडी {c_code} सुरक्षित रखें और ऊपर दिए गए लिंक से कभी भी लाइव प्रगति देखें।\n"
            f"2. वेबसाइट के रजिस्ट्रेशन या 'केस ट्रैक करें' पेज से QR कोड वाला लापता पोस्टर डाउनलोड/प्रिंट करें और स्थानीय व्हाट्सएप ग्रुप व क्षेत्रों में साझा करें।\n"
            f"3. अपना फ़ोन, व्हाट्सएप और ईमेल सक्रिय रखें — जैसे ही एडमिन किसी संभावित मिलान की पुष्टि करेंगे, आपको तुरंत सूचना भेजी जाएगी।\n\n"
            f"धन्यवाद,\nMPIS टीम (Code4Cause)"
        )
    else:
        subject = f"MPIS Registration Confirmed: Case ID {c_code} ({name})"
        body = (
            f"Dear {contact},\n\n"
            f"Your missing person report has been registered with MPIS.\n\n"
            f"• Tracking / Case ID: {c_code}\n"
            f"• Person Name: {name}\n"
            f"• Registered At: {case_doc.get('created_at')} IST\n"
            f"• Track Live Status: {track_url}\n\n"
            f"Recommended Next Steps:\n"
            f"1. Save your Case ID ({c_code}) and check live investigation milestones anytime using the tracking link above.\n"
            f"2. Download and print the shareable Missing Person Poster with QR code (available after registration or on the Track Case page while investigation is ongoing) and share it on community WhatsApp groups.\n"
            f"3. Keep your registered phone, WhatsApp, and email active — you will be notified immediately once an administrator verifies a match.\n\n"
            f"Regards,\nMPIS Team (Code4Cause)"
        )
    return send_email(email, subject, body)

def parse_coord(v, low, high):
    if v in (None, ""):
        return None
    try:
        num = round(float(v), 6)
        if low <= num <= high:
            return num
    except Exception:
        pass
    return None

def save_photo(file_storage, subdir="missing_persons"):
    """Validate + re-encode as JPEG (also strips EXIF/GPS metadata) into the category folder. Returns relative path."""
    if not file_storage or not file_storage.filename:
        raise ValueError("A photo is required")

    ext = file_storage.filename.rsplit(".", 1)[-1].lower() if "." in file_storage.filename else ""
    if ext and ext not in ALLOWED_EXT:
        mimetype = getattr(file_storage, "mimetype", "") or ""
        if not mimetype.startswith("image/"):
            raise ValueError(f"Unsupported file format (.{ext}). Please upload an image.")

    try:
        file_storage.stream.seek(0)
        img = Image.open(file_storage.stream)
        img.load()
    except Exception:
        raise ValueError("The uploaded file is not a valid or readable image. Please select an image file.")

    # Convert transparency cleanly onto a white canvas (PNG, WEBP, GIF, etc.)
    if img.mode in ("RGBA", "LA") or (img.mode == "P" and "transparency" in img.info):
        img = img.convert("RGBA")
        canvas = Image.new("RGB", img.size, (255, 255, 255))
        canvas.paste(img, mask=img.split()[-1])
        img = canvas
    else:
        img = img.convert("RGB")

    img.thumbnail((1600, 1600), Image.Resampling.LANCZOS)
    target_dir = MISSING_DIR if subdir == "missing_persons" else SIGHTING_DIR
    os.makedirs(target_dir, exist_ok=True)
    filename = uuid.uuid4().hex + ".jpg"
    img.save(os.path.join(target_dir, filename), "JPEG", quality=92)
    return f"{subdir}/{filename}"

def resolve_photo_path(photo_ref):
    """Resolve a stored photo reference safely across category folders."""
    norm = (photo_ref or "").replace("\\", "/").lstrip("/")
    if norm.startswith("missing_persons/"):
        return MISSING_DIR, os.path.basename(norm)
    if norm.startswith("sightings/"):
        return SIGHTING_DIR, os.path.basename(norm)
    if norm.startswith("aged/"):
        return AGED_DIR, os.path.basename(norm)
    if norm.startswith("reconstructed/"):
        return RECONSTRUCTED_DIR, os.path.basename(norm)
    return UPLOAD_DIR, os.path.basename(norm)

def save_generated_bytes(jpg_bytes: bytes, subdir: str) -> str:
    target_dir = AGED_DIR if subdir == "aged" else RECONSTRUCTED_DIR
    os.makedirs(target_dir, exist_ok=True)
    fname = uuid.uuid4().hex + ".jpg"
    with open(os.path.join(target_dir, fname), "wb") as f:
        f.write(jpg_bytes)
    return f"{subdir}/{fname}"

def save_record_json(kind, record_id, payload):
    """Persist structured JSON record inside the separate missing_persons or sightings folder."""
    try:
        target_dir = MISSING_DIR if kind == "case" else SIGHTING_DIR
        prefix = "case" if kind == "case" else "sighting"
        os.makedirs(target_dir, exist_ok=True)
        clean_payload = clean_doc(payload)
        file_stem = clean_payload.get("code") or f"{prefix}_{record_id}"
        with open(os.path.join(target_dir, f"{file_stem}.json"), "w", encoding="utf-8") as f:
            json.dump(clean_payload, f, indent=2, ensure_ascii=False)
    except Exception as e:
        print(f"[warn] Failed to write record JSON file: {e}")

def read_photo_bytes(photo_ref):
    folder, fname = resolve_photo_path(photo_ref)
    with open(os.path.join(folder, fname), "rb") as f:
        return Binary(f.read())

def to_vec(vec):   return np.asarray(vec, dtype="float32").tolist()
def from_vec(arr): return np.asarray(arr, dtype="float32")

def embed_photo(photo_ref, is_sketch=False):
    from face_engine import NoFaceError
    folder, fname = resolve_photo_path(photo_ref)
    full_path = os.path.join(folder, fname)
    try:
        return embed_sketch_and_photo(full_path, is_sketch=is_sketch, face_engine=get_engine())
    except NoFaceError:
        if os.path.exists(full_path):
            try:
                os.remove(full_path)
            except OSError:
                pass
        raise ValueError("No face could be detected in that image. Please upload a clearer, front-facing photo or sketch.")
    except Exception as e:
        if os.path.exists(full_path):
            try:
                os.remove(full_path)
            except OSError:
                pass
        raise RuntimeError(f"Face processing error: {e}")

def notify(match_id, case_doc, message, subject=None):
    """Send WhatsApp / SMS and Email alerts and record delivery status in MongoDB."""
    d = db()
    c_code = case_doc.get("code") or f"#{case_doc['id']}"
    pref_lang = normalize_lang(case_doc.get("preferred_language"))
    if subject:
        mail_subject = subject
    elif pref_lang == "hi":
        mail_subject = f"MPIS सूचना: केस {c_code} ({case_doc.get('name', '')}) के संभावित मिलान की पुष्टि"
    else:
        mail_subject = f"MPIS Alert: Verified match for case {c_code} ({case_doc.get('name', '')})"
    targets = []
    phone = case_doc.get("contact_phone")
    if phone:
        wa_ready = is_twilio_whatsapp_configured()
        sms_ready = is_fast2sms_configured()
        if wa_ready:
            targets.append(("WhatsApp", phone))
        if sms_ready or not wa_ready:
            targets.append(("SMS", phone))
    if case_doc.get("contact_email"):
        targets.append(("Email", case_doc["contact_email"]))
    results = []
    for channel, recipient in targets:
        if channel == "WhatsApp":
            status, error = send_whatsapp(recipient, message)
        elif channel == "SMS":
            status, error = send_sms(recipient, message)
        else:
            status, error = send_email(recipient, mail_subject, message)
        doc = {
            "id": next_id(d, "notifications"),
            "match_id": int(match_id),
            "channel": channel,
            "recipient": recipient,
            "message": message,
            "language": pref_lang,
            "status": status,
            "error": error,
            "created_at": now(),
        }
        d.notifications.insert_one(doc)
        results.append({"channel": channel, "recipient": recipient, "status": status, "error": error})
        print(f"[notify:{channel}:{status}] -> {recipient}: {message}" + (f" ({error})" if error else ""))
    return results

_REEMBED_DONE_FOR = set()

def _reembed_collection_for_backbone(d, eng, force: bool = False) -> dict:
    """Re-embed cases & sightings whose stored embedding was built with a different backbone."""
    import tempfile
    target_bb = getattr(eng, "backbone_name", "facenet")
    stats = {"cases": 0, "sightings": 0}
    for coll_name, key in (("missing_persons", "cases"), ("sightings", "sightings")):
        coll = getattr(d, coll_name)
        flt = {} if force else {"embedding_model": {"$ne": target_bb}}
        for doc in coll.find(flt, {"_id": 1, "id": 1, "photo": 1, "photo_bytes": 1, "is_sketch": 1, "aged_photo": 1, "aged_photo_bytes": 1}):
            img_bytes = None
            if doc.get("photo"):
                fld, fn = resolve_photo_path(doc["photo"])
                fp = os.path.join(fld, fn)
                if os.path.isfile(fp):
                    with open(fp, "rb") as f_in:
                        img_bytes = f_in.read()
            if img_bytes is None and doc.get("photo_bytes"):
                img_bytes = bytes(doc["photo_bytes"])
            if not img_bytes:
                continue
            with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as tmp:
                tmp.write(img_bytes)
                tmp_path = tmp.name
            try:
                emb, sk_emb = embed_sketch_and_photo(tmp_path, is_sketch=bool(doc.get("is_sketch")), face_engine=eng)
                upd = {
                    "embedding": to_vec(emb),
                    "sketch_embedding": to_vec(sk_emb) if sk_emb is not None else None,
                    "embedding_model": target_bb,
                }
                if coll_name == "missing_persons" and doc.get("aged_photo"):
                    ag_bytes = None
                    ag_fp = os.path.join(AGED_DIR, os.path.basename(doc["aged_photo"]))
                    if os.path.isfile(ag_fp):
                        with open(ag_fp, "rb") as f_ag:
                            ag_bytes = f_ag.read()
                    elif doc.get("aged_photo_bytes"):
                        ag_bytes = bytes(doc["aged_photo_bytes"])
                    if ag_bytes:
                        with tempfile.NamedTemporaryFile(suffix=".jpg", delete=False) as ag_tmp:
                            ag_tmp.write(ag_bytes)
                            ag_path = ag_tmp.name
                        try:
                            upd["aged_embedding"] = to_vec(eng.embed(ag_path))
                        except Exception:
                            pass
                        finally:
                            if os.path.isfile(ag_path):
                                os.remove(ag_path)
                flt_upd = {"_id": doc["_id"]} if "_id" in doc else {"id": doc["id"]}
                coll.update_one(flt_upd, {"$set": upd})
                stats[key] += 1
            except Exception as exc:
                print(f"[warn] Re-embed skipped for {coll_name} id={doc.get('id')}: {exc}")
            finally:
                if os.path.isfile(tmp_path):
                    os.remove(tmp_path)
    return stats


def _ensure_reembedded_if_needed(d, eng):
    target_bb = getattr(eng, "backbone_name", "facenet")
    if target_bb in _REEMBED_DONE_FOR:
        return
    try:
        needs = (
            d.missing_persons.count_documents({"embedding_model": {"$ne": target_bb}})
            + d.sightings.count_documents({"embedding_model": {"$ne": target_bb}})
        )
        if needs > 0:
            stats = _reembed_collection_for_backbone(d, eng, force=False)
            print(f"[face] Re-embedded stored records to {target_bb}: {stats}")
    except Exception as exc:
        print(f"[warn] Auto re-embed check skipped: {exc}")
    _REEMBED_DONE_FOR.add(target_bb)


def create_matches(case_id=None, sighting_id=None):
    """Compare cases & sightings across standard, age-progressed (>5 yrs), and sketch<->photo embeddings."""
    d, eng = db(), get_engine()
    _ensure_reembedded_if_needed(d, eng)
    created = 0
    if case_id is not None:
        base_doc = d.missing_persons.find_one(
            {"id": int(case_id)},
            {"embedding": 1, "aged_embedding": 1, "sketch_embedding": 1, "is_sketch": 1, "code": 1},
        )
        if not base_doc or not base_doc.get("embedding"):
            return 0
        others = list(d.sightings.find(
            {"embedding": {"$exists": True, "$ne": None}},
            {"id": 1, "code": 1, "embedding": 1, "sketch_embedding": 1, "is_sketch": 1},
        ))
    else:
        base_doc = d.sightings.find_one(
            {"id": int(sighting_id)},
            {"embedding": 1, "sketch_embedding": 1, "is_sketch": 1, "code": 1},
        )
        if not base_doc or not base_doc.get("embedding"):
            return 0
        others = list(d.missing_persons.find(
            {"status": {"$ne": "Closed"}, "embedding": {"$exists": True, "$ne": None}},
            {"id": 1, "code": 1, "embedding": 1, "aged_embedding": 1, "sketch_embedding": 1, "is_sketch": 1},
        ))

    for o in others:
        if not o.get("embedding"):
            continue
        case_doc = base_doc if case_id is not None else o
        sight_doc = o if case_id is not None else base_doc
        c_id = int(case_id) if case_id is not None else int(o["id"])
        s_id = int(o["id"]) if case_id is not None else int(sighting_id)
        s_code = sight_doc.get("code") or f"#{s_id}"

        c_emb = from_vec(case_doc["embedding"])
        s_emb = from_vec(sight_doc["embedding"])
        use_sketch = bool(case_doc.get("is_sketch") or sight_doc.get("is_sketch"))

        matched_via = "direct"
        best_dist = None
        best_score = None
        aged_dist_val = None
        aged_score_val = None
        is_hit = False

        if use_sketch:
            sk_thr = 0.72 if getattr(eng, "_is_arcface", False) else None
            cv_sk = from_vec(case_doc.get("sketch_embedding") or case_doc["embedding"])
            sv_sk = from_vec(sight_doc.get("sketch_embedding") or sight_doc["embedding"])
            dist_sk, thr_sk, sc_sk = sketch_distance(cv_sk, sv_sk, fallback_threshold=sk_thr)
            if dist_sk < thr_sk:
                is_hit = True
                best_dist, best_score = dist_sk, sc_sk
                matched_via = "sketch"
            if case_doc.get("aged_embedding"):
                d_ag, thr_ag, sc_ag = sketch_distance(from_vec(case_doc["aged_embedding"]), sv_sk, fallback_threshold=sk_thr)
                aged_dist_val, aged_score_val = float(d_ag), int(sc_ag)
                if d_ag < thr_ag and not is_hit:
                    is_hit = True
                    best_dist, best_score = d_ag, sc_ag
                    matched_via = "sketch_aged"
        else:
            dist_orig = eng.distance(c_emb, s_emb)
            best_dist = dist_orig
            if case_doc.get("aged_embedding"):
                dist_aged = eng.distance(from_vec(case_doc["aged_embedding"]), s_emb)
                aged_dist_val = float(dist_aged)
                aged_score_val = int(eng.score(dist_aged))
                if dist_aged < dist_orig:
                    best_dist = dist_aged
                    matched_via = "age_progressed"
            if best_dist < eng.threshold:
                is_hit = True
                best_score = eng.score(best_dist)

        if not is_hit:
            continue
        if d.matches.find_one({"case_id": c_id, "sighting_id": s_id}, {"_id": 1}):
            continue
        try:
            d.matches.insert_one({
                "id": next_id(d, "matches"),
                "case_id": c_id,
                "sighting_id": s_id,
                "distance": float(best_dist),
                "score": int(best_score),
                "aged_distance": aged_dist_val,
                "aged_score": aged_score_val,
                "matched_via": matched_via,
                "status": "pending",
                "reviewed_by": None,
                "reviewed_at": None,
                "created_at": now(),
            })
        except DuplicateKeyError:
            continue
        created += 1
        via_txt = (
            " (via cross-modal sketch match)" if "sketch" in matched_via
            else (" (via age-progressed image)" if matched_via == "age_progressed" else "")
        )
        log(c_id, f"Probable match flagged with sighting {s_code} ({best_score}% confidence){via_txt}")
        d.missing_persons.update_one(
            {"id": c_id, "status": {"$in": ["Active", "Under Investigation"]}},
            {"$set": {"status": "Probable Match Found", "updated_at": now()}},
        )
    return created

# ---------------------------------------------------------------- public API
@app.get("/")
def index():
    return send_from_directory(FRONTEND_DIR, "index.html")

@app.get("/api/health")
def health():
    db_ok = False
    db_error = None
    try:
        d = db()
        d.command("ping")
        db_ok = True
    except Exception as e:
        db_error = str(e)

    ai_ok = False
    ai_error = None
    ai_model = None
    ai_backbone = None
    ai_thr = None
    try:
        deep_ai = (request.args.get("deep") or "").lower() in ("1", "true", "yes")
        if engine is not None or deep_ai:
            eng = get_engine()
            ai_model = type(eng.model).__name__
            ai_backbone = getattr(eng, "backbone_name", ai_model)
            ai_thr = round(float(eng.threshold), 3)
            ai_ok = True
        else:
            from face_engine import _resolve_arcface_path
            has_arc = _resolve_arcface_path() is not None
            ai_backbone = os.environ.get("FACE_BACKBONE", "auto").strip().lower()
            if ai_backbone == "auto":
                ai_backbone = "arcface" if has_arc else "facenet"
            ai_model = "IResNet(lazy)" if ai_backbone == "arcface" else "FaceNet(lazy)"
            ai_ok = True
    except Exception as e:
        ai_error = str(e)

    is_cloud = bool(os.environ.get("RENDER") or os.environ.get("PORT"))
    status_code = 200 if (db_ok and ai_ok) else (503 if not db_ok else 200)
    return jsonify({
        "status": "healthy" if db_ok and ai_ok else ("degraded" if db_ok else "database_disconnected"),
        "mongodb": {
            "connected": db_ok,
            "uri_set": bool(os.environ.get("MONGO_URI")),
            "error": db_error,
        },
        "ai_engine": {
            "ready": ai_ok,
            "model": ai_model,
            "backbone": ai_backbone,
            "threshold": ai_thr,
            "error": ai_error,
        },
        "environment": "cloud" if is_cloud else "local",
        "timestamp": now(),
    }), status_code

@app.route("/api/whatsapp-reply", methods=["GET", "POST"])
def whatsapp_webhook():
    """Twilio incoming WhatsApp webhook to return bilingual auto-reply."""
    reply_msg = (
        "Thank you for contacting MPIS (Missing Person Identification System).\n"
        "Report or track a case: https://missing-report.onrender.com\n\n"
        "MPIS से संपर्क करने के लिए धन्यवाद। लापता व्यक्ति की रिपोर्ट या केस ट्रैक करने के लिए ऊपर दिए गए लिंक पर जाएँ। "
        "आपातकालीन सहायता के लिए 112 पर कॉल करें।"
    )
    twiml = f"""<?xml version="1.0" encoding="UTF-8"?>
<Response>
    <Message>{reply_msg}</Message>
</Response>"""
    return Response(twiml, mimetype="application/xml")

@app.post("/api/cases")
def register_case():
    f = request.form
    name = clean(f.get("name"), 100)
    if not name: return err("Name is required")
    age = None
    if f.get("age"):
        try:
            age = int(f["age"])
            assert 0 <= age <= 120
        except Exception:
            return err("Age when missing must be a number between 0 and 120")
    current_age_input = None
    if f.get("current_age"):
        try:
            current_age_input = int(f["current_age"])
            assert 0 <= current_age_input <= 120
        except Exception:
            return err("Current age must be a number between 0 and 120")

    date_missing = clean(f.get("date_missing"), 20)
    age_meta = compute_age_metadata(date_missing, age, current_age_input)

    phone = clean(f.get("contact_phone"), 20)
    email = clean(f.get("contact_email"), 120)
    pref_lang = normalize_lang(f.get("preferred_language"))
    lat = parse_coord(f.get("latitude"), -90.0, 90.0)
    lng = parse_coord(f.get("longitude"), -180.0, 180.0)
    user_marked_sketch = str(f.get("is_sketch") or "").lower() in ("1", "true", "yes", "on")

    if not phone and not email:
        return err("Please give a phone number or email so we can contact you if a match is verified")
    if phone and not re.fullmatch(r"[+\d][\d\s\-]{6,18}", phone): return err("Phone number looks invalid")
    if email and not re.fullmatch(r"[^@\s]+@[^@\s]+\.[^@\s]+", email): return err("Email looks invalid")
    try:
        photo = save_photo(request.files.get("photo"), "missing_persons")
        folder, fname = resolve_photo_path(photo)
        full_path = os.path.join(folder, fname)
        is_sketch, _ = detect_if_sketch(full_path, user_marked=user_marked_sketch)
        emb, sk_emb = embed_photo(photo, is_sketch=is_sketch)
        photo_bytes = read_photo_bytes(photo)
    except (ValueError, RuntimeError) as e:
        return err(str(e))

    # Investigator-only generated visualizations
    reconstructed_photo = None
    reconstructed_photo_bytes = None
    sketch_engine_name = None
    if is_sketch:
        try:
            rec_bytes, sketch_engine_name = reconstruct_photo_from_sketch(full_path)
            reconstructed_photo = save_generated_bytes(rec_bytes, "reconstructed")
            reconstructed_photo_bytes = Binary(rec_bytes)
        except Exception as e:
            print(f"[warn] Sketch reconstruction failed: {e}")

    aged_photo = None
    aged_photo_bytes = None
    aged_embedding = None
    age_engine_name = None
    age_prog_err = None
    if age_meta["should_age_progress"]:
        try:
            src_for_aging = (
                os.path.join(RECONSTRUCTED_DIR, os.path.basename(reconstructed_photo))
                if reconstructed_photo
                else full_path
            )
            ag_bytes, age_engine_name = generate_aged_face(
                src_for_aging,
                est_age=age,
                target_age=age_meta["estimated_current_age"],
                years_missing=age_meta["years_missing"],
                gender=clean(f.get("gender"), 20),
                mtcnn=getattr(get_engine(), "mtcnn", None),
            )
            aged_photo = save_generated_bytes(ag_bytes, "aged")
            aged_photo_bytes = Binary(ag_bytes)
            ag_full = os.path.join(AGED_DIR, os.path.basename(aged_photo))
            try:
                aged_embedding = to_vec(get_engine().embed(ag_full))
            except Exception:
                aged_embedding = None
        except Exception as e:
            age_prog_err = str(e)
            print(f"[warn] Age progression failed: {e}")

    d = db()
    case_id = next_id(d, "missing_persons")
    ts = now()
    case_code = format_code("missing_person", case_id, ts)
    poster_token = uuid.uuid4().hex
    doc = {
        "id": case_id,
        "code": case_code,
        "name": name,
        "age": age,
        "current_age": age_meta["estimated_current_age"],
        "years_missing": age_meta["years_missing"],
        "gender": clean(f.get("gender"), 20),
        "last_seen_location": clean(f.get("last_seen_location")),
        "latitude": lat,
        "longitude": lng,
        "date_missing": date_missing,
        "marks": clean(f.get("marks"), 500),
        "contact_name": clean(f.get("contact_name"), 100),
        "contact_phone": phone,
        "contact_email": email,
        "preferred_language": pref_lang,
        "poster_token": poster_token,
        "photo": photo,
        "photo_bytes": photo_bytes,
        "embedding": to_vec(emb),
        "sketch_embedding": to_vec(sk_emb) if sk_emb is not None else None,
        "embedding_model": getattr(get_engine(), "backbone_name", "facenet"),
        "is_sketch": bool(is_sketch),
        "reconstructed_photo": reconstructed_photo,
        "reconstructed_photo_bytes": reconstructed_photo_bytes,
        "sketch_engine": sketch_engine_name,
        "aged_photo": aged_photo,
        "aged_photo_bytes": aged_photo_bytes,
        "aged_embedding": aged_embedding,
        "aged_target_age": age_meta["estimated_current_age"] if aged_photo else None,
        "age_engine": age_engine_name,
        "age_engine_ver": 3 if aged_photo else None,
        "status": "Active",
        "created_at": ts,
        "updated_at": ts,
    }
    d.missing_persons.insert_one(doc)
    log(case_id, f"Case {case_code} registered (alert language: {pref_lang.upper()})")
    if is_sketch:
        log(case_id, f"Sketch upload identified — investigator preview generated ({sketch_engine_name})")
    if aged_photo:
        log(case_id, f"Missing {age_meta['years_missing']} yrs (>5 yrs) — age-progressed image generated for est. age {age_meta['estimated_current_age']} ({age_engine_name})")
    elif age_prog_err:
        log(case_id, f"Age progression could not run during upload ({age_prog_err}); will retry in Full Case Report")
    reg_email_status, reg_email_err = "not_provided", None
    if email:
        try:
            reg_email_status, reg_email_err = send_registration_email(doc)
            if reg_email_status == "sent":
                log(case_id, "Registration confirmation email sent with tracking details")
        except Exception as e:
            reg_email_status, reg_email_err = "failed", str(e)
    try:
        create_matches(case_id=case_id)
    except Exception as e:
        print(f"[warn] Match scanning encountered an issue: {e}")
    latest = d.missing_persons.find_one({"id": case_id})
    if latest:
        save_record_json("case", case_id, latest)
    # Privacy: public users are NOT told whether a match exists - only authorised staff review matches.
    ok_msg = (
        "केस दर्ज हो गया है। स्थिति ट्रैक करने के लिए अपनी केस आईडी सहेजें।"
        if pref_lang == "hi"
        else "Case registered. Keep your Case ID to track its status."
    )
    return jsonify({
        "case_id": case_code,
        "numeric_id": case_id,
        "preferred_language": pref_lang,
        "poster_token": poster_token,
        "is_sketch": bool(is_sketch),
        "photo_url": f"/api/cases/{case_code}/poster-photo?token={poster_token}",
        "registration_email_status": reg_email_status,
        "registration_email_to": _mask_email(email),
        "registration_email_error": reg_email_err,
        "message": ok_msg,
    }), 201

@app.post("/api/sightings")
def report_sighting():
    f = request.form
    location = clean(f.get("location"))
    report_lang = normalize_lang(f.get("report_language"))
    lat = parse_coord(f.get("latitude"), -90.0, 90.0)
    lng = parse_coord(f.get("longitude"), -180.0, 180.0)
    user_marked_sketch = str(f.get("is_sketch") or "").lower() in ("1", "true", "yes", "on")
    if not location: return err("Please tell us where the person was seen")
    try:
        photo = save_photo(request.files.get("photo"), "sightings")
        folder, fname = resolve_photo_path(photo)
        full_path = os.path.join(folder, fname)
        is_sketch, _ = detect_if_sketch(full_path, user_marked=user_marked_sketch)
        emb, sk_emb = embed_photo(photo, is_sketch=is_sketch)
        photo_bytes = read_photo_bytes(photo)
    except (ValueError, RuntimeError) as e:
        return err(str(e))

    reconstructed_photo = None
    reconstructed_photo_bytes = None
    sketch_engine_name = None
    if is_sketch:
        try:
            rec_bytes, sketch_engine_name = reconstruct_photo_from_sketch(full_path)
            reconstructed_photo = save_generated_bytes(rec_bytes, "reconstructed")
            reconstructed_photo_bytes = Binary(rec_bytes)
        except Exception as e:
            print(f"[warn] Sighting sketch reconstruction failed: {e}")

    d = db()
    sighting_id = next_id(d, "sightings")
    ts = now()
    sighting_code = format_code("sighting", sighting_id, ts)
    doc = {
        "id": sighting_id,
        "code": sighting_code,
        "location": location,
        "latitude": lat,
        "longitude": lng,
        "description": clean(f.get("description"), 800),
        "reporter_name": clean(f.get("reporter_name"), 100),
        "reporter_contact": clean(f.get("reporter_contact"), 120),
        "report_language": report_lang,
        "photo": photo,
        "photo_bytes": photo_bytes,
        "embedding": to_vec(emb),
        "sketch_embedding": to_vec(sk_emb) if sk_emb is not None else None,
        "embedding_model": getattr(get_engine(), "backbone_name", "facenet"),
        "is_sketch": bool(is_sketch),
        "reconstructed_photo": reconstructed_photo,
        "reconstructed_photo_bytes": reconstructed_photo_bytes,
        "sketch_engine": sketch_engine_name,
        "created_at": ts,
    }
    d.sightings.insert_one(doc)
    save_record_json("sighting", sighting_id, doc)
    try:
        create_matches(sighting_id=sighting_id)
    except Exception as e:
        print(f"[warn] Match scanning encountered an issue: {e}")
    for m in d.matches.find({"sighting_id": sighting_id}, {"case_id": 1}):
        crow = d.missing_persons.find_one({"id": m["case_id"]})
        if crow:
            save_record_json("case", m["case_id"], crow)
    ok_msg = (
        "धन्यवाद। आपकी रिपोर्ट सबमिट हो गई है और एडमिन द्वारा इसकी समीक्षा की जाएगी।"
        if report_lang == "hi"
        else "Thank you. Your report was submitted and will be reviewed by an administrator."
    )
    return jsonify({"sighting_id": sighting_code, "numeric_id": sighting_id,
                    "report_language": report_lang, "message": ok_msg}), 201

def _sanitize_public_event(event_text: str) -> dict:
    txt = (event_text or "").strip()
    low = txt.lower()
    if "registration confirmation email" in low:
        return {
            "label_en": "Registration confirmation & tracking details sent to registered email",
            "label_hi": "पंजीकरण पुष्टि और केस ट्रैकिंग विवरण पंजीकृत ईमेल पर भेजा गया",
        }
    if "registered" in low:
        return {
            "label_en": "Case registered & AI biometric index activated",
            "label_hi": "केस दर्ज किया गया और AI फेस स्कैन सक्रिय हुआ",
        }
    if "verified" in low:
        return {
            "label_en": "Potential sighting verified by administrator & alert dispatched",
            "label_hi": "एडमिन द्वारा मिलान सत्यापित कर परिवार को सूचना भेजी गई",
        }
    if "alert resent" in low:
        return {
            "label_en": "Follow-up update sent to registered family contact",
            "label_hi": "पंजीकृत परिवार संपर्क को अनुवर्ती सूचना भेजी गई",
        }
    if "probable match flagged" in low:
        return {
            "label_en": "AI scan flagged a potential lead for administrator review",
            "label_hi": "AI स्कैन ने एडमिन समीक्षा के लिए संभावित संकेत चिह्नित किया",
        }
    if "rejected" in low:
        return {
            "label_en": "Automated lead reviewed and cleared by administrator",
            "label_hi": "एडमिन द्वारा संभावित संकेत की समीक्षा पूरी कर ली गई",
        }
    if "reopened" in low:
        return {
            "label_en": "Lead reopened for additional review",
            "label_hi": "अतिरिक्त समीक्षा के लिए पुनः खोला गया",
        }
    if "status changed to" in low:
        new_st = txt.split("to", 1)[-1].strip()
        return {
            "label_en": f"Case status updated to {new_st}",
            "label_hi": f"केस स्थिति अपडेट हुई: {new_st}",
        }
    return {
        "label_en": "Case update recorded",
        "label_hi": "केस अपडेट दर्ज किया गया",
    }

@app.get("/api/cases/<case_ref>/status")
def case_status(case_ref):
    ref = clean(case_ref, 40).upper()
    flt = {"id": int(ref)} if ref.isdigit() else {"code": ref}
    d = db()
    r = d.missing_persons.find_one(
        flt,
        {
            "_id": 0, "id": 1, "code": 1, "status": 1, "created_at": 1,
            "updated_at": 1, "preferred_language": 1, "contact_phone": 1, "contact_email": 1,
        },
    )
    if not r: return err("No case found with that ID", 404)
    hist_rows = list(d.history.find({"case_id": r["id"]}, {"_id": 0, "event": 1, "created_at": 1}).sort("id", 1))
    timeline = []
    for h in hist_rows:
        item = _sanitize_public_event(h.get("event"))
        item["created_at"] = h.get("created_at")
        timeline.append(item)
    match_count = d.matches.count_documents({"case_id": r["id"]})
    verified_matches = list(d.matches.find({"case_id": r["id"], "status": "verified"}, {"_id": 0, "id": 1, "reviewed_at": 1}))
    verified_mids = [vm["id"] for vm in verified_matches]
    sent_channels = []
    last_alert_at = None
    if verified_mids:
        sent_notifs = list(
            d.notifications.find(
                {"match_id": {"$in": verified_mids}, "status": "sent"},
                {"_id": 0, "channel": 1, "created_at": 1},
            ).sort("id", -1)
        )
        sent_channels = list(dict.fromkeys(n["channel"] for n in sent_notifs if n.get("channel")))
        if sent_notifs:
            last_alert_at = sent_notifs[0].get("created_at")
    status_val = r["status"]
    is_verified = status_val == "Verified"
    is_closed = status_val == "Closed"
    is_ongoing = status_val in ("Active", "Under Investigation", "Probable Match Found")
    stages = {
        "registered": True,
        "scanning": True,
        "under_review": status_val in ("Under Investigation", "Probable Match Found", "Verified", "Closed") or match_count > 0,
        "resolved": status_val in ("Verified", "Closed"),
    }
    return jsonify({
        "id": r.get("code") or str(r["id"]),
        "numeric_id": r["id"],
        "status": status_val,
        "is_ongoing": is_ongoing,
        "is_verified": is_verified,
        "is_closed": is_closed,
        "created_at": r.get("created_at") or r["updated_at"],
        "updated_at": r["updated_at"],
        "preferred_language": normalize_lang(r.get("preferred_language")),
        "contact_hint": {
            "phone_masked": _mask_phone(r.get("contact_phone") or ""),
            "email_masked": _mask_email(r.get("contact_email") or ""),
        },
        "alert_dispatched": {
            "sent": bool(sent_channels) or is_verified,
            "channels": sent_channels,
            "last_sent_at": last_alert_at or (verified_matches[0].get("reviewed_at") if verified_matches else None),
        },
        "stages": stages,
        "timeline": timeline,
    })   # privacy-safe public timeline - no personal data or photos

@app.post("/api/cases/<case_ref>/poster-data")
def public_poster_data(case_ref):
    """Privacy-gated endpoint: unlocks poster data & photo URL for the verified case owner."""
    ref = clean(case_ref, 40).upper()
    flt = {"id": int(ref)} if ref.isdigit() else {"code": ref}
    payload = request.get_json(silent=True) or {}
    token = clean(payload.get("token"), 80)
    verify = clean(payload.get("verify"), 120)
    c = db().missing_persons.find_one(flt, {"_id": 0, "embedding": 0, "photo_bytes": 0})
    if not c:
        return err("No case found with that ID", 404)
    if not _verify_case_owner(c, token=token, verify=verify):
        return err("Verification failed. Please enter the last 4 digits of your registered phone number or your registered email.", 403)
    from urllib.parse import quote
    code = c.get("code") or str(c["id"])
    auth_param = f"token={quote(token, safe='')}" if token and token == c.get("poster_token") else f"verify={quote(verify, safe='')}"
    return jsonify({
        "ok": True,
        "code": code,
        "name": c.get("name"),
        "age": c.get("age"),
        "gender": c.get("gender"),
        "date_missing": c.get("date_missing"),
        "last_seen_location": c.get("last_seen_location"),
        "marks": c.get("marks"),
        "is_sketch": bool(c.get("is_sketch")),
        "preferred_language": normalize_lang(c.get("preferred_language")),
        "photo_url": f"/api/cases/{code}/poster-photo?{auth_param}",
    })

@app.get("/api/cases/<case_ref>/poster-photo")
def public_poster_photo(case_ref):
    """Serve missing person photo only to verified case owner for poster generation."""
    ref = clean(case_ref, 40).upper()
    flt = {"id": int(ref)} if ref.isdigit() else {"code": ref}
    token = clean(request.args.get("token"), 80)
    verify = clean(request.args.get("verify"), 120)
    c = db().missing_persons.find_one(flt, {"_id": 0, "embedding": 0})
    if not c:
        return err("Not found", 404)
    if not _verify_case_owner(c, token=token, verify=verify):
        return err("Verification required", 403)
    photo_bytes = _load_photo_bytes_for_doc(c)
    if not photo_bytes:
        return err("Image not found", 404)
    return Response(photo_bytes, mimetype="image/jpeg")

@app.get("/api/stats")
def stats():
    d = db()
    return jsonify({
        "cases": d.missing_persons.count_documents({}),
        "sightings": d.sightings.count_documents({}),
        "verified": d.missing_persons.count_documents({"status": {"$in": ["Verified", "Closed"]}}),
    })

@app.get("/api/next-ids")
def next_ids():
    """Return the next preview IDs for missing person and sighting forms."""
    d = db()
    c_doc = d.counters.find_one({"_id": "missing_persons"}) or {}
    s_doc = d.counters.find_one({"_id": "sightings"}) or {}
    ts = now()
    return jsonify({
        "case_id": format_code("missing_person", int(c_doc.get("seq", 0)) + 1, ts),
        "sighting_id": format_code("sighting", int(s_doc.get("seq", 0)) + 1, ts),
    })

# ---------------------------------------------------------------- auth
@app.post("/api/login")
def login():
    j = request.get_json(silent=True) or {}
    u = db().users.find_one({"username": clean(j.get("username"), 50)})
    if not u or not check_password_hash(u["password_hash"], j.get("password") or ""):
        return err("Wrong username or password", 401)
    session["user"] = u["username"]
    return jsonify({"user": u["username"]})

@app.post("/api/logout")
def logout():
    session.clear()
    return jsonify({"ok": True})

@app.get("/api/me")
def me():
    return jsonify({"user": session.get("user")})

# ---------------------------------------------------------------- admin API
@app.get("/api/admin/overview")
@admin_required
def overview():
    d = db()
    by_status = {s: 0 for s in CASE_STATUSES}
    for r in d.missing_persons.aggregate([{"$group": {"_id": "$status", "c": {"$sum": 1}}}]):
        if r["_id"] in by_status:
            by_status[r["_id"]] = r["c"]
    pending = d.matches.count_documents({"status": "pending"})
    return jsonify({
        "by_status": by_status,
        "pending_matches": pending,
        "sightings": d.sightings.count_documents({}),
    })

ADMIN_OMIT = {
    "_id": 0,
    "embedding": 0,
    "aged_embedding": 0,
    "sketch_embedding": 0,
    "photo_bytes": 0,
    "aged_photo_bytes": 0,
    "reconstructed_photo_bytes": 0,
}

@app.get("/api/admin/cases")
@admin_required
def admin_cases():
    q, status = clean(request.args.get("q"), 100), clean(request.args.get("status"), 30)
    flt = {}
    if q:
        rx = {"$regex": re.escape(q), "$options": "i"}
        ors = [{"name": rx}, {"last_seen_location": rx}, {"code": rx}]
        if q.isdigit():
            ors.append({"id": int(q)})
        flt["$or"] = ors
    if status:
        flt["status"] = status
    rows = db().missing_persons.find(flt, ADMIN_OMIT).sort("id", -1).limit(300)
    return jsonify(list(rows))

def _ensure_case_aged_and_matched(d, case_id: int, force_verify: bool = False, regen_aged: bool = False):
    """Ensure >5-year missing case has age-progressed image + FaceEngine embedding + match scan."""
    r = d.missing_persons.find_one({"id": case_id})
    if not r:
        return None, None
    age_meta = compute_age_metadata(r.get("date_missing"), r.get("age"), r.get("current_age"))
    updates = {}
    if r.get("years_missing") is None or float(r.get("years_missing") or 0) != age_meta["years_missing"]:
        updates["years_missing"] = age_meta["years_missing"]
    if r.get("current_age") is None and age_meta["estimated_current_age"] is not None:
        updates["current_age"] = age_meta["estimated_current_age"]

    generated_now = False
    age_error = None
    if age_meta["should_age_progress"] and (regen_aged or not r.get("aged_photo") or int(r.get("age_engine_ver") or 0) < 3):
        # Recover source image onto disk if ephemeral filesystem restarted
        src_path = None
        if r.get("reconstructed_photo"):
            cand = os.path.join(RECONSTRUCTED_DIR, os.path.basename(r["reconstructed_photo"]))
            if os.path.isfile(cand):
                src_path = cand
            elif r.get("reconstructed_photo_bytes"):
                os.makedirs(RECONSTRUCTED_DIR, exist_ok=True)
                with open(cand, "wb") as fp:
                    fp.write(bytes(r["reconstructed_photo_bytes"]))
                src_path = cand
        if src_path is None and r.get("photo"):
            fld, fn = resolve_photo_path(r["photo"])
            cand = os.path.join(fld, fn)
            if os.path.isfile(cand):
                src_path = cand
            elif r.get("photo_bytes"):
                os.makedirs(fld, exist_ok=True)
                with open(cand, "wb") as fp:
                    fp.write(bytes(r["photo_bytes"]))
                src_path = cand
        if src_path is None and r.get("photo_bytes"):
            os.makedirs(MISSING_DIR, exist_ok=True)
            cand = os.path.join(MISSING_DIR, f"recover_{case_id}.jpg")
            with open(cand, "wb") as fp:
                fp.write(bytes(r["photo_bytes"]))
            src_path = cand

        if not src_path or not os.path.isfile(src_path):
            age_error = "Source photo file missing from storage"
        else:
            try:
                ag_bytes, age_engine_name = generate_aged_face(
                    src_path,
                    est_age=r.get("age"),
                    target_age=age_meta["estimated_current_age"],
                    years_missing=age_meta["years_missing"],
                    gender=r.get("gender"),
                    mtcnn=getattr(get_engine(), "mtcnn", None),
                )
                aged_photo = save_generated_bytes(ag_bytes, "aged")
                ag_full = os.path.join(AGED_DIR, os.path.basename(aged_photo))
                try:
                    aged_emb = to_vec(get_engine().embed(ag_full))
                except Exception:
                    aged_emb = None
                updates.update({
                    "aged_photo": aged_photo,
                    "aged_photo_bytes": Binary(ag_bytes),
                    "aged_embedding": aged_emb,
                    "aged_target_age": age_meta["estimated_current_age"],
                    "age_engine": age_engine_name,
                    "age_engine_ver": 3,
                })
                generated_now = True
            except Exception as exc:
                age_error = str(exc)
                print(f"[warn] On-demand age progression failed for case {case_id}: {exc}")

    if updates:
        d.missing_persons.update_one({"id": case_id}, {"$set": updates})
        if generated_now:
            log(case_id, f"Missing {age_meta['years_missing']} yrs (>5 yrs) — age-progressed image formed & queued for FaceEngine verification")
    if age_error:
        log(case_id, f"Age progression retry note: {age_error}")
    if generated_now or force_verify:
        try:
            create_matches(case_id=case_id)
        except Exception as exc:
            print(f"[warn] On-demand verification scan failed for case {case_id}: {exc}")
    return d.missing_persons.find_one({"id": case_id}, ADMIN_OMIT), age_error


def _case_matches_enriched(d, case_id: int) -> list[dict]:
    m_rows = list(d.matches.find({"case_id": case_id}, {"_id": 0}).sort([("score", -1), ("id", -1)]))
    if not m_rows:
        return []
    s_ids = list({m["sighting_id"] for m in m_rows})
    sights = {s["id"]: s for s in d.sightings.find({"id": {"$in": s_ids}}, ADMIN_OMIT)}
    out = []
    for m in m_rows:
        s = sights.get(m["sighting_id"], {})
        out.append({
            **m,
            "sighting_code": s.get("code") or f"#{m['sighting_id']}",
            "sighting_location": s.get("location") or "-",
            "sighting_photo": s.get("photo"),
            "seen_at": s.get("created_at"),
        })
    return out


@app.get("/api/admin/cases/<int:case_id>")
@admin_required
def admin_case(case_id):
    d = db()
    r, age_error = _ensure_case_aged_and_matched(d, case_id, force_verify=False)
    if not r: return err("Not found", 404)
    hist = list(d.history.find({"case_id": case_id}, {"_id": 0, "event": 1, "actor": 1, "created_at": 1}).sort("id", 1))
    matches = _case_matches_enriched(d, case_id)
    return jsonify({"case": r, "history": hist, "matches": matches, "age_error": age_error})


@app.post("/api/admin/reembed")
@admin_required
def admin_reembed():
    """Re-compute all stored embeddings with the active backbone (e.g. ArcFace) and scan for matches."""
    d, eng = db(), get_engine()
    stats = _reembed_collection_for_backbone(d, eng, force=True)
    new_matches = 0
    for c in d.missing_persons.find({"status": {"$ne": "Closed"}, "embedding": {"$ne": None}}, {"id": 1}):
        new_matches += create_matches(case_id=c["id"]) or 0
    return jsonify({"ok": True, "backbone": getattr(eng, "backbone_name", "facenet"), "reembedded": stats, "new_matches": new_matches})


@app.post("/api/admin/cases/<int:case_id>/verify-aged")
@admin_required
def verify_case_aged(case_id):
    """Run FaceEngine verification of this case (including >5yr aged image) against all sightings."""
    payload = request.get_json(silent=True) or {}
    regen = bool(payload.get("regen"))
    d = db()
    before_count = d.matches.count_documents({"case_id": case_id})
    r, age_error = _ensure_case_aged_and_matched(d, case_id, force_verify=True, regen_aged=regen)
    if not r:
        return err("Not found", 404)
    matches = _case_matches_enriched(d, case_id)
    hist = list(d.history.find({"case_id": case_id}, {"_id": 0, "event": 1, "actor": 1, "created_at": 1}).sort("id", 1))
    return jsonify({
        "ok": True,
        "new_matches": max(0, len(matches) - before_count),
        "case": r,
        "matches": matches,
        "history": hist,
        "age_error": age_error,
    })

@app.patch("/api/admin/cases/<int:case_id>/status")
@admin_required
def set_status(case_id):
    status = (request.get_json(silent=True) or {}).get("status")
    if status not in CASE_STATUSES: return err("Invalid status")
    d = db()
    res = d.missing_persons.update_one({"id": case_id}, {"$set": {"status": status, "updated_at": now()}})
    if not res.matched_count: return err("Not found", 404)
    log(case_id, f"Status changed to {status}", session["user"])
    save_record_json("case", case_id, d.missing_persons.find_one({"id": case_id}))
    return jsonify({"ok": True})

@app.get("/api/admin/matches")
@admin_required
def admin_matches():
    d = db()
    status = clean(request.args.get("status"), 20) or "pending"
    m_rows = list(d.matches.find({"status": status}, {"_id": 0}).sort([("score", -1), ("id", -1)]).limit(200))
    if not m_rows:
        return jsonify([])
    case_ids = list({m["case_id"] for m in m_rows})
    sighting_ids = list({m["sighting_id"] for m in m_rows})
    cases = {c["id"]: c for c in d.missing_persons.find({"id": {"$in": case_ids}}, ADMIN_OMIT)}
    sightings = {s["id"]: s for s in d.sightings.find({"id": {"$in": sighting_ids}}, ADMIN_OMIT)}
    out = []
    for m in m_rows:
        c = cases.get(m["case_id"])
        s = sightings.get(m["sighting_id"])
        if not c or not s:
            continue
        out.append({
            "id": m["id"], "score": m["score"], "distance": m["distance"], "status": m["status"],
            "matched_via": m.get("matched_via") or "direct",
            "created_at": m["created_at"], "reviewed_by": m.get("reviewed_by"), "reviewed_at": m.get("reviewed_at"),
            "case_id": c["id"], "case_code": c.get("code") or f"#{c['id']}", "name": c["name"], "age": c.get("age"), "gender": c.get("gender"),
            "current_age": c.get("current_age"), "years_missing": c.get("years_missing"),
            "last_seen_location": c.get("last_seen_location"), "case_photo": c["photo"],
            "aged_photo": c.get("aged_photo"), "aged_target_age": c.get("aged_target_age"), "age_engine": c.get("age_engine"),
            "is_sketch": bool(c.get("is_sketch")), "reconstructed_photo": c.get("reconstructed_photo"),
            "case_lat": c.get("latitude"), "case_lng": c.get("longitude"),
            "contact_name": c.get("contact_name"), "contact_phone": c.get("contact_phone"), "contact_email": c.get("contact_email"),
            "preferred_language": normalize_lang(c.get("preferred_language")),
            "sighting_id": s["id"], "sighting_code": s.get("code") or f"#{s['id']}", "sighting_location": s["location"], "description": s.get("description"),
            "sighting_is_sketch": bool(s.get("is_sketch")), "sighting_reconstructed_photo": s.get("reconstructed_photo"),
            "sighting_lat": s.get("latitude"), "sighting_lng": s.get("longitude"),
            "gps_distance_km": haversine_km(c.get("latitude"), c.get("longitude"), s.get("latitude"), s.get("longitude")),
            "seen_at": s["created_at"], "sighting_photo": s["photo"],
        })
    return jsonify(out)

def _load_photo_bytes_for_doc(doc, key_photo="photo", key_bytes="photo_bytes"):
    if not doc:
        return None
    if doc.get(key_bytes):
        return bytes(doc[key_bytes])
    if doc.get(key_photo):
        try:
            return bytes(read_photo_bytes(doc[key_photo]))
        except Exception:
            return None
    return None

@app.get("/api/admin/matches/<int:mid>")
@admin_required
def admin_match_detail(mid):
    """Full combined report for a match: match metadata, complete missing person case, sighting, history, and sent alerts."""
    d = db()
    m = d.matches.find_one({"id": mid}, {"_id": 0})
    if not m: return err("Match not found", 404)
    c = d.missing_persons.find_one({"id": m["case_id"]}, ADMIN_OMIT)
    s = d.sightings.find_one({"id": m["sighting_id"]}, ADMIN_OMIT)
    hist = list(d.history.find({"case_id": m["case_id"]}, {"_id": 0, "event": 1, "actor": 1, "created_at": 1}).sort("id", 1))
    notifs = list(d.notifications.find({"match_id": mid}, {"_id": 0}).sort("id", -1))
    gps_km = haversine_km(
        (c or {}).get("latitude"), (c or {}).get("longitude"),
        (s or {}).get("latitude"), (s or {}).get("longitude"),
    )
    return jsonify({"match": m, "case": c, "sighting": s, "history": hist, "notifications": notifs, "gps_distance_km": gps_km})

@app.get("/api/admin/matches/<int:mid>/pdf")
@admin_required
def admin_match_pdf(mid):
    """Generate and download a formatted A4 PDF investigation dossier for this match."""
    d = db()
    m = d.matches.find_one({"id": mid}, {"_id": 0})
    if not m: return err("Match not found", 404)
    c = d.missing_persons.find_one({"id": m["case_id"]}, {"_id": 0, "embedding": 0, "aged_embedding": 0, "sketch_embedding": 0})
    s = d.sightings.find_one({"id": m["sighting_id"]}, {"_id": 0, "embedding": 0, "sketch_embedding": 0})
    hist = list(d.history.find({"case_id": m["case_id"]}, {"_id": 0, "event": 1, "actor": 1, "created_at": 1}).sort("id", 1))
    notifs = list(d.notifications.find({"match_id": mid}, {"_id": 0}).sort("id", -1))
    c_bytes = _load_photo_bytes_for_doc(c)
    s_bytes = _load_photo_bytes_for_doc(s)
    aged_bytes = _load_photo_bytes_for_doc(c, "aged_photo", "aged_photo_bytes")
    rec_c_bytes = _load_photo_bytes_for_doc(c, "reconstructed_photo", "reconstructed_photo_bytes")
    rec_s_bytes = _load_photo_bytes_for_doc(s, "reconstructed_photo", "reconstructed_photo_bytes")
    pdf_bytes = build_match_report_pdf(
        m, c, s, hist, notifs, c_bytes, s_bytes, now(),
        aged_photo_bytes=aged_bytes,
        case_reconstructed_bytes=rec_c_bytes,
        sighting_reconstructed_bytes=rec_s_bytes,
    )
    return Response(
        pdf_bytes,
        mimetype="application/pdf",
        headers={"Content-Disposition": f'attachment; filename="MPIS_Match_Report_{mid}.pdf"'},
    )

def make_alert_message(case, sighting=None, custom_msg=None):
    if custom_msg and str(custom_msg).strip():
        return clean(str(custom_msg), 800)
    c_code = case.get("code") or f"#{case['id']}"
    lang = normalize_lang(case.get("preferred_language"))
    if lang == "hi":
        contact = case.get("contact_name") or "परिवार"
        loc = (sighting or {}).get("location") or case.get("last_seen_location") or "रिपोर्ट किया गया क्षेत्र"
        name = case.get("name") or "लापता व्यक्ति"
        return (
            f"नमस्ते {contact}, MPIS सूचना: {name} ({c_code}) के संभावित देखे जाने की पुष्टि "
            f"{loc} के पास हुई है। हमारे अधिकारी शीघ्र आपसे संपर्क करेंगे। "
            f"केस ट्रैक करें: https://missing-report.onrender.com/#/track"
        )
    contact = case.get("contact_name") or "Family"
    loc = (sighting or {}).get("location") or case.get("last_seen_location") or "the reported area"
    name = case.get("name") or "the missing person"
    return (
        f"Dear {contact}, MPIS Update: A possible sighting of {name} ({c_code}) "
        f"has been verified near {loc}. An officer will contact you shortly. "
        f"Track case: https://missing-report.onrender.com/#/track"
    )

@app.post("/api/admin/matches/<int:mid>/<action>")
@admin_required
def review_match(mid, action):
    if action not in ("verify", "reject", "reopen"): return err("Invalid action")
    payload = request.get_json(silent=True) or {}
    custom_msg = payload.get("message")
    d = db()
    m = d.matches.find_one({"id": mid})
    if not m: return err("Not found", 404)
    case = d.missing_persons.find_one({"id": m["case_id"]})
    sight = d.sightings.find_one({"id": m["sighting_id"]})
    c_code = case.get("code") or f"#{case['id']}"
    s_code = (sight or {}).get("code") or f"#{m['sighting_id']}"
    ts = now()
    results = []
    if action == "verify":
        was_verified = (m["status"] == "verified")
        d.matches.update_one({"id": mid}, {"$set": {"status": "verified", "reviewed_by": session["user"], "reviewed_at": ts}})
        d.missing_persons.update_one({"id": case["id"]}, {"$set": {"status": "Verified", "updated_at": ts}})
        log(case["id"], f"Match with sighting {s_code} VERIFIED", session["user"])
        if not was_verified:
            msg = make_alert_message(case, sight, custom_msg)
            results = notify(mid, case, msg)
    elif action == "reject":
        d.matches.update_one({"id": mid}, {"$set": {"status": "rejected", "reviewed_by": session["user"], "reviewed_at": ts}})
        log(case["id"], f"Match with sighting {s_code} rejected", session["user"])
        has_verified = d.matches.find_one({"case_id": case["id"], "status": "verified"})
        has_pending = d.matches.find_one({"case_id": case["id"], "status": "pending"})
        if not has_verified:
            next_status = "Probable Match Found" if has_pending else "Active"
            d.missing_persons.update_one({"id": case["id"]}, {"$set": {"status": next_status, "updated_at": ts}})
    else:
        d.matches.update_one({"id": mid}, {"$set": {"status": "pending", "reviewed_by": None, "reviewed_at": None}})
        log(case["id"], f"Match with sighting {s_code} reopened for review", session["user"])
        has_verified = d.matches.find_one({"case_id": case["id"], "status": "verified"})
        if not has_verified and case["status"] in ("Active", "Verified"):
            d.missing_persons.update_one({"id": case["id"]}, {"$set": {"status": "Probable Match Found", "updated_at": ts}})
    save_record_json("case", case["id"], d.missing_persons.find_one({"id": case["id"]}))
    return jsonify({"ok": True, "results": results})

@app.post("/api/admin/matches/<int:mid>/notify")
@admin_required
def resend_match_alert(mid):
    """Allow staff to resend SMS/Email alert for a verified match."""
    payload = request.get_json(silent=True) or {}
    custom_msg = payload.get("message")
    d = db()
    m = d.matches.find_one({"id": mid})
    if not m: return err("Not found", 404)
    case = d.missing_persons.find_one({"id": m["case_id"]})
    if not case: return err("Case not found", 404)
    sight = d.sightings.find_one({"id": m["sighting_id"]})
    msg = make_alert_message(case, sight, custom_msg)
    results = notify(mid, case, msg)
    log(case["id"], f"Family alert resent for match #{mid}", session["user"])
    return jsonify({"ok": True, "results": results})

@app.get("/api/admin/sightings")
@admin_required
def admin_sightings():
    rows = db().sightings.find({}, ADMIN_OMIT).sort("id", -1).limit(200)
    return jsonify(list(rows))

CASE_EXPORT_FIELDS = [
    ("code", "Case ID"),
    ("name", "Name"),
    ("age", "Age When Missing"),
    ("current_age", "Current Age"),
    ("years_missing", "Years Missing"),
    ("gender", "Gender"),
    ("date_missing", "Date Missing"),
    ("last_seen_location", "Last Seen Location"),
    ("latitude", "Latitude"),
    ("longitude", "Longitude"),
    ("marks", "Identifying Marks"),
    ("is_sketch", "Sketch Uploaded"),
    ("contact_name", "Contact Name"),
    ("contact_phone", "Contact Phone"),
    ("contact_email", "Contact Email"),
    ("preferred_language", "Alert Language"),
    ("status", "Status"),
    ("created_at", "Registered At"),
    ("updated_at", "Updated At"),
]

SIGHTING_EXPORT_FIELDS = [
    ("code", "Sighting ID"),
    ("location", "Location"),
    ("latitude", "Latitude"),
    ("longitude", "Longitude"),
    ("description", "Description"),
    ("is_sketch", "Sketch Uploaded"),
    ("reporter_name", "Reporter Name"),
    ("reporter_contact", "Reporter Contact"),
    ("report_language", "Report Language"),
    ("created_at", "Reported At"),
]

def _format_export_bytes(kind: str, cols: list[tuple[str, str]], rows: list[dict], fmt: str, ts: str) -> tuple[bytes, str, str]:
    import csv, io
    stem = "MPIS_Cases_Export" if kind == "cases" else "MPIS_Sightings_Export"
    if fmt == "csv":
        sio = io.StringIO()
        writer = csv.writer(sio)
        writer.writerow([label for _, label in cols])
        for r in rows:
            writer.writerow([r.get(k, "") if r.get(k) is not None else "" for k, _ in cols])
        return sio.getvalue().encode("utf-8-sig"), "text/csv; charset=utf-8", f"{stem}.csv"
    if fmt == "json":
        filtered = [{k: r.get(k) for k, _ in cols} for r in rows]
        return json.dumps(filtered, indent=2, ensure_ascii=False).encode("utf-8"), "application/json; charset=utf-8", f"{stem}.json"
    title = "MPIS Missing Person Cases Export" if kind == "cases" else "MPIS Sightings Export"
    pdf_bytes = build_records_table_pdf(title, cols, rows, ts)
    return pdf_bytes, "application/pdf", f"{stem}.pdf"

@app.post("/api/admin/export/<kind>")
@admin_required
def admin_export(kind):
    """Export selected (or all) Cases or Sightings in chosen fields and formats (CSV, PDF, JSON, or multi-format ZIP)."""
    if kind not in ("cases", "sightings"):
        return err("Invalid export kind", 400)
    payload = request.get_json(silent=True) or {}
    req_ids = payload.get("ids")
    req_fields = payload.get("fields")
    req_formats = payload.get("formats") or ([payload.get("format")] if payload.get("format") else ["csv"])

    field_catalog = CASE_EXPORT_FIELDS if kind == "cases" else SIGHTING_EXPORT_FIELDS
    valid_map = dict(field_catalog)
    if req_fields and isinstance(req_fields, list):
        cols = [(f, valid_map[f]) for f in req_fields if f in valid_map]
    else:
        cols = list(field_catalog)
    if not cols:
        cols = list(field_catalog)

    allowed_fmts = [f for f in req_formats if f in ("csv", "pdf", "json")]
    formats = list(dict.fromkeys(allowed_fmts)) or ["csv"]

    d = db()
    coll = d.missing_persons if kind == "cases" else d.sightings
    flt = {}
    if isinstance(req_ids, list) and req_ids:
        clean_ids = [int(x) for x in req_ids if str(x).isdigit()]
        if clean_ids:
            flt["id"] = {"$in": clean_ids}
    rows = list(coll.find(flt, ADMIN_OMIT).sort("id", -1).limit(1000))
    for r in rows:
        if not r.get("code"):
            r["code"] = f"#{r['id']}"

    ts = now()
    if len(formats) == 1:
        data, mime, fname = _format_export_bytes(kind, cols, rows, formats[0], ts)
        return Response(data, mimetype=mime, headers={"Content-Disposition": f'attachment; filename="{fname}"'})

    import io, zipfile
    zbuf = io.BytesIO()
    with zipfile.ZipFile(zbuf, "w", zipfile.ZIP_DEFLATED) as zf:
        for fmt in formats:
            data, _, fname = _format_export_bytes(kind, cols, rows, fmt, ts)
            zf.writestr(fname, data)
    stem = "MPIS_Cases_Export" if kind == "cases" else "MPIS_Sightings_Export"
    return Response(zbuf.getvalue(), mimetype="application/zip", headers={"Content-Disposition": f'attachment; filename="{stem}.zip"'})

@app.get("/api/admin/notifications")
@admin_required
def admin_notifications():
    d = db()
    rows = list(d.notifications.find({}, {"_id": 0}).sort("id", -1).limit(100))
    match_ids = list({n["match_id"] for n in rows if n.get("match_id") is not None})
    matches = {m["id"]: m for m in d.matches.find({"id": {"$in": match_ids}}, {"_id": 0})} if match_ids else {}
    case_ids = list({m["case_id"] for m in matches.values()})
    sighting_ids = list({m["sighting_id"] for m in matches.values()})
    cases = {c["id"]: c for c in d.missing_persons.find({"id": {"$in": case_ids}}, {"_id": 0, "id": 1, "code": 1, "name": 1, "status": 1})} if case_ids else {}
    sightings = {s["id"]: s for s in d.sightings.find({"id": {"$in": sighting_ids}}, {"_id": 0, "id": 1, "code": 1, "location": 1})} if sighting_ids else {}
    for n in rows:
        m = matches.get(n.get("match_id"))
        if m:
            c = cases.get(m["case_id"], {})
            s = sightings.get(m["sighting_id"], {})
            n["case_id"] = m["case_id"]
            n["case_code"] = c.get("code") or f"#{m['case_id']}"
            n["sighting_id"] = m["sighting_id"]
            n["sighting_code"] = s.get("code") or f"#{m['sighting_id']}"
            n["score"] = m["score"]
            n["match_status"] = m["status"]
            n["case_name"] = c.get("name")
            n["case_status"] = c.get("status")
            n["sighting_location"] = s.get("location")
    return jsonify(rows)

@app.get("/api/admin/images/<path:name>")
@admin_required
def image(name):
    # photos and investigator-generated visuals are sensitive: only logged-in staff can view them
    folder, fname = resolve_photo_path(name)
    if os.path.isfile(os.path.join(folder, fname)):
        return send_from_directory(folder, fname)
    norm = (name or "").replace("\\", "/").lstrip("/")
    d = db()
    checks = [
        (d.missing_persons, "photo", "photo_bytes"),
        (d.sightings, "photo", "photo_bytes"),
        (d.missing_persons, "aged_photo", "aged_photo_bytes"),
        (d.missing_persons, "reconstructed_photo", "reconstructed_photo_bytes"),
        (d.sightings, "reconstructed_photo", "reconstructed_photo_bytes"),
    ]
    for coll, path_field, bytes_field in checks:
        doc = coll.find_one({path_field: norm}, {bytes_field: 1})
        if doc and doc.get(bytes_field):
            return Response(bytes(doc[bytes_field]), mimetype="image/jpeg")
    return err("Image not found", 404)

@app.errorhandler(413)
def too_big(_):
    return err("Photo is too large (max 10 MB)", 413)

@app.errorhandler(Exception)
def handle_exception(e):
    # Pass through standard HTTP errors (like 404, 401, 403, 413)
    if isinstance(e, HTTPException):
        return jsonify({"error": e.description}), e.code

    traceback.print_exc()

    # Friendly, actionable messages for database errors
    if isinstance(e, PyMongoError) or "mongo" in type(e).__name__.lower():
        uri_val = os.environ.get("MONGO_URI", "").strip()
        if not uri_val:
            msg = (
                "Database error: MONGO_URI environment variable is not configured. "
                "Please add MONGO_URI in your Render Dashboard (Environment tab) "
                "with your MongoDB Atlas connection string."
            )
        elif "<password>" in uri_val or "<db_password>" in uri_val:
            msg = (
                "Database error: MONGO_URI still contains the '<password>' placeholder. "
                "Please replace it with your actual MongoDB Atlas password in Render Environment settings."
            )
        else:
            msg = (
                "Database connection error: Could not reach MongoDB. "
                "Please check your MONGO_URI and ensure MongoDB Atlas -> Network Access -> "
                "IP Access List has '0.0.0.0/0' (Allow access from anywhere) enabled."
            )
        return jsonify({"error": msg, "details": str(e)}), 503

    # For other unhandled exceptions: return JSON so UI shows actual problem instead of raw HTTP 500
    return jsonify({
        "error": f"Server error ({type(e).__name__}): {str(e)}"
    }), 500

if __name__ == "__main__":
    try:
        init_db()
    except PyMongoError as e:
        print("[error] Could not connect to MongoDB. Start MongoDB locally or set MONGO_URI:", e)
        raise SystemExit(1)
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port, debug=False)
