"""
Run notifications.

Always printed. Also posted to ``NOTIFY_WEBHOOK_URL`` when set; the payload
``{"content": text}`` is what Discord webhooks accept. A failed notification
never stops the agent.
"""

from __future__ import annotations

import json
import sys
import urllib.request


class Notifier:
    def __init__(self, webhook_url: str | None = None, timeout: float = 10.0) -> None:
        self.webhook_url = webhook_url or None
        self.timeout = timeout

    def send(self, text: str) -> bool:
        print(text)
        if not self.webhook_url:
            return False
        try:
            req = urllib.request.Request(
                self.webhook_url,
                data=json.dumps({"content": text[:1900]}).encode("utf-8"),
                headers={"Content-Type": "application/json", "User-Agent": "trading-lab-agent"},
                method="POST",
            )
            with urllib.request.urlopen(req, timeout=self.timeout):
                return True
        except Exception as exc:  # noqa: BLE001 - notifications must never crash a run
            print(f"warning: notification failed: {exc}", file=sys.stderr)
            return False
