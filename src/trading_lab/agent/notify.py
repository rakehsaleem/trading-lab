"""
Run notifications.

Every message is printed. It is also sent to each channel configured in ``.env``:

- Telegram: ``TELEGRAM_BOT_TOKEN`` and ``TELEGRAM_CHAT_ID`` (see docs/AGENT.md).
- Any webhook: ``NOTIFY_WEBHOOK_URL``, posted as ``{"content": text}`` (Discord's format).

A failed notification never stops the agent, and the bot token is never printed.
"""

from __future__ import annotations

import json
import sys
import urllib.parse
import urllib.request
from typing import Any

TELEGRAM_API = "https://api.telegram.org"
TELEGRAM_LIMIT = 4096


class Notifier:
    def __init__(
        self,
        webhook_url: str | None = None,
        telegram_token: str | None = None,
        telegram_chat_id: str | None = None,
        timeout: float = 10.0,
    ) -> None:
        self.webhook_url = webhook_url or None
        self.telegram_token = telegram_token or None
        self.telegram_chat_id = telegram_chat_id or None
        self.timeout = timeout

    @classmethod
    def from_env(cls, env: dict[str, str]) -> Notifier:
        return cls(
            env.get("NOTIFY_WEBHOOK_URL"),
            env.get("TELEGRAM_BOT_TOKEN"),
            env.get("TELEGRAM_CHAT_ID"),
        )

    @property
    def channels(self) -> list[str]:
        out = []
        if self.telegram_token and self.telegram_chat_id:
            out.append("telegram")
        if self.webhook_url:
            out.append("webhook")
        return out

    def send(self, text: str) -> bool:
        """Print ``text`` and send it to every channel; True if any channel accepted it."""
        print(text)
        ok = False
        if "telegram" in self.channels:
            ok |= self._try(
                "telegram",
                lambda: self.telegram_call(
                    "sendMessage", {"chat_id": self.telegram_chat_id, "text": text[:TELEGRAM_LIMIT]}
                ),
            )
        if self.webhook_url:
            ok |= self._try("webhook", lambda: self._post_json(self.webhook_url, text))
        return ok

    def telegram_call(self, method: str, params: dict[str, Any] | None = None) -> Any:
        """Call a Telegram Bot API method and return its ``result``."""
        if not self.telegram_token:
            raise RuntimeError("TELEGRAM_BOT_TOKEN is not set")
        url = f"{TELEGRAM_API}/bot{self.telegram_token}/{method}"
        data = urllib.parse.urlencode(params or {}).encode("utf-8")
        req = urllib.request.Request(url, data=data, headers={"User-Agent": "trading-lab-agent"})
        with urllib.request.urlopen(req, timeout=self.timeout) as resp:
            body = json.loads(resp.read().decode("utf-8"))
        if not body.get("ok"):
            raise RuntimeError(f"Telegram {method} failed: {body.get('description')}")
        return body["result"]

    def _post_json(self, url: str, text: str) -> None:
        req = urllib.request.Request(
            url,
            data=json.dumps({"content": text[:1900]}).encode("utf-8"),
            headers={"Content-Type": "application/json", "User-Agent": "trading-lab-agent"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=self.timeout):
            pass

    def _try(self, channel: str, fn: Any) -> bool:
        try:
            fn()
            return True
        except Exception as exc:  # noqa: BLE001 - notifications must never crash a run
            print(f"warning: {channel} notification failed: {self.redact(exc)}", file=sys.stderr)
            return False

    def redact(self, value: Any) -> str:
        text = str(value)
        for secret in (self.telegram_token, self.webhook_url):
            if secret:
                text = text.replace(secret, "***")
        return text
