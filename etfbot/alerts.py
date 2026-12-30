"""Send the run summary to your phone through a Telegram bot (optional)."""
from __future__ import annotations

from . import env


def send(text: str, enabled: bool) -> str | None:
    """Returns an error message if sending failed, else None."""
    if not enabled:
        return None
    try:
        import requests
        token = env.get("TELEGRAM_BOT_TOKEN")
        chat_id = env.get("TELEGRAM_CHAT_ID")
        r = requests.post(f"https://api.telegram.org/bot{token}/sendMessage",
                          json={"chat_id": chat_id, "text": text[:4000]}, timeout=15)
        if not r.ok:
            return f"Telegram error {r.status_code}"
    except Exception as exc:
        return f"Telegram not sent: {exc}"
    return None
