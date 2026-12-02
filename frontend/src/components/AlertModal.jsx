import { useState } from "react";

function waDigits(phone) {
  const digits = String(phone || "").replace(/\D/g, "");
  if (!digits) return "";
  if (digits.length === 10) return "91" + digits;
  if (digits.length === 11 && digits.startsWith("0")) return "91" + digits.slice(1);
  return digits;
}

export default function AlertModal({ title, submitLabel, contactName, phone, email, defaultMessage, onClose, onSend }) {
  const [message, setMessage] = useState(defaultMessage);
  const [error, setError] = useState("");
  const [sending, setSending] = useState(false);

  const digits = waDigits(phone);
  const waHref = digits ? `https://wa.me/${digits}?text=${encodeURIComponent(message.trim())}` : "";

  async function submit() {
    const trimmed = message.trim();
    if (!trimmed) {
      setError("Please enter a message before sending.");
      return;
    }
    setError("");
    setSending(true);
    try {
      await onSend(trimmed);
      onClose();
    } catch (ex) {
      setError(ex.message || "Failed to send alert");
      setSending(false);
    }
  }

  return (
    <div className="modal" onClick={(e) => e.target === e.currentTarget && onClose()}>
      <div className="box" style={{ maxWidth: 540 }}>
        <h2 style={{ marginBottom: 8 }}>{title}</h2>
        <div className="facts" style={{ marginBottom: 12 }}>
          <strong>To:</strong> {contactName || "Family"}
          {phone && <> · <strong>WhatsApp / Phone:</strong> {phone}</>}
          {email && <> · <strong>Email:</strong> {email}</>}
        </div>
        <label>
          Personalized WhatsApp &amp; Email Message
          <textarea
            rows={5}
            maxLength={800}
            style={{ marginTop: 4 }}
            value={message}
            onChange={(e) => setMessage(e.target.value)}
          />
        </label>
        <div className="notice" style={{ marginTop: 10, fontSize: ".84rem" }}>
          Edit the message above as needed. Automated WhatsApp sends your full text when a 24-hour Twilio WhatsApp session is active, or click <strong>Open in WhatsApp</strong> to send directly from your own WhatsApp.
        </div>
        <div className="error" style={{ marginTop: 8 }}>{error}</div>
        <div className="actions" style={{ justifyContent: "flex-end", marginTop: 14 }}>
          <button className="btn ghost small" type="button" onClick={onClose}>Cancel</button>
          {waHref && (
            <a className="btn ghost small" href={waHref} target="_blank" rel="noopener noreferrer">
              💬 Open in WhatsApp
            </a>
          )}
          <button className="btn ok small" type="button" disabled={sending} onClick={submit}>
            {sending ? "Sending…" : submitLabel}
          </button>
        </div>
      </div>
    </div>
  );
}
