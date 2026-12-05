"""
Append-only run ledger: one JSON line per agent run in ``state/ledger.jsonl``.

It is the agent's memory between runs (which sessions were already traded,
the highest equity seen) and the audit trail of every decision and order.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

# Runs with these statuses count as "this session was handled" for idempotency.
FINAL_STATUSES = {"submitted", "no_trade"}


class Ledger:
    def __init__(self, state_dir: Path) -> None:
        self.state_dir = Path(state_dir)
        self.path = self.state_dir / "ledger.jsonl"

    def append(self, record: dict[str, Any]) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        with open(self.path, "a", encoding="utf-8") as f:
            f.write(json.dumps(record, default=str, sort_keys=True) + "\n")

    def records(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        out = []
        for line in self.path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                out.append(json.loads(line))
        return out

    def handled(self, session: str, symbol: str) -> dict[str, Any] | None:
        """The last non-dry-run record that finished ``session`` for ``symbol``, if any."""
        for rec in reversed(self.records()):
            if (
                rec.get("session") == session
                and rec.get("symbol") == symbol
                and not rec.get("dry_run")
                and rec.get("status") in FINAL_STATUSES
            ):
                return rec
        return None

    def peak_equity(self) -> float | None:
        values = [
            float(r["account"]["equity"])
            for r in self.records()
            if not r.get("dry_run") and isinstance(r.get("account"), dict)
        ]
        return max(values) if values else None

    @property
    def kill_file(self) -> Path:
        return self.state_dir / "KILL"

    def killed(self) -> bool:
        return self.kill_file.exists()

    def kill(self, reason: str) -> None:
        self.state_dir.mkdir(parents=True, exist_ok=True)
        self.kill_file.write_text(reason + "\n", encoding="utf-8")

    def resume(self) -> bool:
        if self.kill_file.exists():
            self.kill_file.unlink()
            return True
        return False
