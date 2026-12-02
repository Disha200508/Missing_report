"""
Delivery helpers for WhatsApp / SMS (Twilio, Fast2SMS) and Email (Resend, SendGrid, SMTP) alerts.
All credentials are read from environment variables (or backend/.env).
"""
import os
import re
import json
import datetime
import smtplib
from email.message import EmailMessage

try:
    from zoneinfo import ZoneInfo
    IST = ZoneInfo("Asia/Kolkata")
except Exception:
    IST = datetime.timezone(datetime.timedelta(hours=5, minutes=30))


def _ist_now():
    return datetime.datetime.now(IST)


def is_twilio_whatsapp_configured() -> bool:
    sid = os.environ.get("TWILIO_SID", "").strip()
    token = os.environ.get("TWILIO_TOKEN", "").strip()
    from_num = os.environ.get("TWILIO_FROM", "").strip()
    flag = os.environ.get("TWILIO_WHATSAPP", "").lower() in ("1", "true")
    return bool(sid and token and from_num and (from_num.startswith("whatsapp:") or flag))


def is_fast2sms_configured() -> bool:
    return bool(os.environ.get("FAST2SMS_API_KEY", "").strip())


def normalize_phone(raw: str, default_country: str | None = None) -> str:
    """Normalize local phone numbers to E.164 format (e.g. 7618103393 -> +917618103393)."""
    country = (default_country or os.environ.get("DEFAULT_COUNTRY_CODE", "+91")).strip()
    cleaned = re.sub(r"[\s\-()]", "", (raw or "").strip())
    if not cleaned:
        return ""
    if cleaned.startswith("+"):
        return "+" + re.sub(r"\D", "", cleaned[1:])
    digits = re.sub(r"\D", "", cleaned)
    if digits.startswith("0") and len(digits) == 11:
        digits = digits[1:]
    if len(digits) == 10 and country:
        return f"{country}{digits}"
    return "+" + digits


def send_sms_via_fast2sms(phone: str, body: str) -> tuple[str, str | None] | None:
    """Send direct Indian SMS via Fast2SMS (requires FAST2SMS_API_KEY)."""
    api_key = os.environ.get("FAST2SMS_API_KEY", "").strip()
    if not api_key:
        return None
    digits = re.sub(r"\D", "", phone)[-10:]
    if len(digits) != 10:
        return "failed", "Invalid 10-digit Indian phone number for Fast2SMS."
    try:
        import requests
        is_unicode = any(ord(ch) > 127 for ch in body)
        r = requests.get(
            "https://www.fast2sms.com/dev/bulkV2",
            headers={"authorization": api_key},
            params={
                "route": "q",
                "message": body[:150],
                "language": "unicode" if is_unicode else "english",
                "flash": "0",
                "numbers": digits,
            },
            timeout=15,
        )
        res = r.json()
        if res.get("return") is True:
            return "sent", None
        return "failed", str(res.get("message") or res)
    except Exception as exc:
        return "failed", f"Fast2SMS error: {exc}"


def _twilio_whatsapp_send(to_num: str, body: str) -> tuple[str, str | None]:
    """Send a personalized WhatsApp message via Twilio.
    Tries full freeform personalized body first (works inside 24h sandbox/session window),
    and falls back to TWILIO_CONTENT_SID template only if outside the 24h session window.
    """
    sid = os.environ.get("TWILIO_SID", "").strip()
    token = os.environ.get("TWILIO_TOKEN", "").strip()
    from_num = os.environ.get("TWILIO_FROM", "").strip()
    content_sid = os.environ.get("TWILIO_CONTENT_SID", "").strip()

    if not (sid and token and from_num):
        return "not_configured", "Set TWILIO_SID, TWILIO_TOKEN, and TWILIO_FROM to send WhatsApp alerts."

    dest = to_num if to_num.startswith("whatsapp:") else f"whatsapp:{to_num}"
    sender = from_num if from_num.startswith("whatsapp:") else f"whatsapp:{from_num}"
    display_sender = sender.replace("whatsapp:", "")

    try:
        from twilio.rest import Client
        client = Client(sid, token)
        try:
            # 1. Try direct personalized freeform message first (no template wrapper or truncation)
            client.messages.create(body=body, from_=sender, to=dest)
            return "sent", None
        except Exception as freeform_exc:
            freeform_err = str(freeform_exc)
            needs_template = any(
                k in freeform_err
                for k in ("ContentSid", "63016", "outside the allowed window", "session", "template")
            )
            if needs_template and content_sid:
                date_str = _ist_now().strftime("%b %d")
                client.messages.create(
                    content_sid=content_sid,
                    content_variables=json.dumps({"1": date_str, "2": body[:200]}),
                    from_=sender,
                    to=dest,
                )
                return (
                    "sent",
                    f"Sent via template fallback (24h window expired; send 'join twilio-trail' to {display_sender} for full custom text)",
                )
            raise freeform_exc
    except Exception as exc:
        err_msg = str(exc)
        if any(k in err_msg for k in ("63015", "63016", "ContentSid", "outside the allowed window", "Sandbox")):
            err_msg += (
                f" (Sandbox session expired or not joined: send 'join twilio-trail' "
                f"from WhatsApp {to_num} to {display_sender}, or use 'Open in WhatsApp' in the modal.)"
            )
        return "failed", err_msg


def send_whatsapp(phone: str, body: str) -> tuple[str, str | None]:
    """Send personalized WhatsApp alert via Twilio."""
    to_num = normalize_phone(phone)
    if not to_num:
        return "failed", "Invalid phone number."
    return _twilio_whatsapp_send(to_num, body)


def send_sms(phone: str, body: str) -> tuple[str, str | None]:
    """Send SMS / WhatsApp alert. Supports Fast2SMS (India) and Twilio."""
    # Fast2SMS check (direct SMS to Indian mobile numbers)
    fast2sms_res = send_sms_via_fast2sms(phone, body)
    if fast2sms_res is not None:
        return fast2sms_res

    sid = os.environ.get("TWILIO_SID", "").strip()
    token = os.environ.get("TWILIO_TOKEN", "").strip()
    from_num = os.environ.get("TWILIO_FROM", "").strip()

    if not (sid and token and from_num):
        return "not_configured", "Set TWILIO_SID, TWILIO_TOKEN, and TWILIO_FROM (or FAST2SMS_API_KEY) to send SMS/WhatsApp."

    to_num = normalize_phone(phone)
    if not to_num:
        return "failed", "Invalid phone number."

    if is_twilio_whatsapp_configured():
        return _twilio_whatsapp_send(to_num, body)

    try:
        from twilio.rest import Client
        client = Client(sid, token)
        client.messages.create(body=body, from_=from_num, to=to_num)
        return "sent", None
    except Exception as exc:
        err_msg = str(exc)
        if "Invalid template name" in err_msg or "predefined SMS templates" in err_msg:
            err_msg += " (India TRAI DLT blocks custom text on trial SMS. Use WhatsApp Sandbox or FAST2SMS_API_KEY from fast2sms.com)."
        return "failed", err_msg


def send_email_via_api(to_addr: str, subject: str, body: str) -> tuple[str, str | None] | None:
    """Send email via HTTP API (Resend or SendGrid) over port 443 to bypass cloud SMTP port blocks."""
    resend_key = os.environ.get("RESEND_API_KEY", "").strip()
    if resend_key:
        try:
            import requests
            sender = os.environ.get("RESEND_FROM", "").strip() or "MPIS Alerts <onboarding@resend.dev>"
            r = requests.post(
                "https://api.resend.com/emails",
                headers={"Authorization": f"Bearer {resend_key}", "Content-Type": "application/json"},
                json={"from": sender, "to": [to_addr.strip()], "subject": subject, "text": body},
                timeout=15,
            )
            if r.status_code in (200, 201):
                return "sent", None
            return "failed", f"Resend API error ({r.status_code}): {r.text}"
        except Exception as exc:
            return "failed", f"Resend error: {exc}"

    sendgrid_key = os.environ.get("SENDGRID_API_KEY", "").strip()
    if sendgrid_key:
        try:
            import requests
            sender = os.environ.get("SENDGRID_FROM", "").strip() or os.environ.get("SMTP_FROM", "").strip()
            if not sender:
                return "not_configured", "Set SENDGRID_FROM with your verified sender email address."
            r = requests.post(
                "https://api.sendgrid.com/v3/mail/send",
                headers={"Authorization": f"Bearer {sendgrid_key}", "Content-Type": "application/json"},
                json={
                    "personalizations": [{"to": [{"email": to_addr.strip()}]}],
                    "from": {"email": sender},
                    "subject": subject,
                    "content": [{"type": "text/plain", "value": body}],
                },
                timeout=15,
            )
            if r.status_code in (200, 202):
                return "sent", None
            return "failed", f"SendGrid error ({r.status_code}): {r.text}"
        except Exception as exc:
            return "failed", f"SendGrid error: {exc}"

    return None


def send_email(to_addr: str, subject: str, body: str) -> tuple[str, str | None]:
    """Send Email via HTTP API or SMTP (forcing IPv4). Returns (status, error_message)."""
    # Prefer HTTP API (Resend / SendGrid) if configured, as cloud providers like Render block raw SMTP ports
    api_result = send_email_via_api(to_addr, subject, body)
    if api_result is not None:
        return api_result

    host = os.environ.get("SMTP_HOST", "").strip()
    port = int(os.environ.get("SMTP_PORT", "587") or 587)
    user = os.environ.get("SMTP_USER", "").strip()
    password = os.environ.get("SMTP_PASS", "").strip()
    sender = os.environ.get("SMTP_FROM", "").strip() or user

    if not (host and user and password and sender):
        return "not_configured", "Set SMTP_HOST, SMTP_USER, and SMTP_PASS (or RESEND_API_KEY) to send emails."

    msg = EmailMessage()
    msg["Subject"] = subject
    msg["From"] = sender
    msg["To"] = to_addr.strip()
    msg.set_content(body)

    # Force IPv4 socket binding to avoid [Errno 101] Network is unreachable on cloud IPv6 containers
    source_addr = ("0.0.0.0", 0)

    try:
        if port == 465:
            with smtplib.SMTP_SSL(host, port, timeout=15, source_address=source_addr) as server:
                server.login(user, password)
                server.send_message(msg)
        else:
            with smtplib.SMTP(host, port, timeout=15, source_address=source_addr) as server:
                server.ehlo()
                server.starttls()
                server.ehlo()
                server.login(user, password)
                server.send_message(msg)
        return "sent", None
    except Exception as exc:
        err_msg = str(exc)
        if "Network is unreachable" in err_msg or "101" in err_msg or "timed out" in err_msg.lower():
            err_msg += " (Note: Render free tier blocks outbound SMTP ports. To bypass, add RESEND_API_KEY from resend.com in Render Environment)."
        return "failed", err_msg
