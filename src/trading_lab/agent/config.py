"""
Agent settings and broker credentials.

Settings come from the ``agent:`` section of the project config (see
``config/config.example.yaml``). Credentials come only from environment
variables or the git-ignored ``.env`` file in the project root, and are never
printed or written to the ledger.
"""

from __future__ import annotations

import os
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

from ..config import get_config_value
from ..paths import get_project_root


@dataclass(frozen=True)
class AgentConfig:
    """What the agent trades and the limits it must respect."""

    symbol: str = "SPY"
    strategy: str = "trend_voltarget"  # the rule validated in the study (E1b, TR_voltarget)
    trend_window: int = 200
    target_vol: float = 0.15
    vol_span: int = 20
    # Dollars the agent may use. None = the whole account equity. Never more than the cash held:
    # the agent does not borrow, even in a margin account.
    capital: float | None = None
    # Skip trades smaller than this fraction of capital, so tiny daily changes in the
    # volatility weight do not create a trade every day.
    rebalance_band: float = 0.05
    # Risk limits. When breached, the agent may still reduce the position but not add to it.
    max_daily_loss: float = 0.03  # vs the previous day's closing equity
    max_drawdown: float = 0.25  # vs the highest equity the ledger has recorded
    bars_history: int = 400  # daily bars downloaded each run (>= trend_window + warm-up)
    # Live trading needs all three: this flag, ALPACA_PAPER=false, and ``--live`` on the command.
    allow_live: bool = False
    state_dir: str = "state"

    def __post_init__(self) -> None:
        if not 0 < self.target_vol < 2:
            raise ValueError(f"target_vol must be in (0, 2), got {self.target_vol}")
        if not 0 <= self.rebalance_band < 1:
            raise ValueError(f"rebalance_band must be in [0, 1), got {self.rebalance_band}")
        if not 0 < self.max_daily_loss < 1 or not 0 < self.max_drawdown < 1:
            raise ValueError("max_daily_loss and max_drawdown must be in (0, 1)")
        if self.capital is not None and self.capital <= 0:
            raise ValueError(f"capital must be positive, got {self.capital}")
        if self.bars_history < self.trend_window + 50:
            raise ValueError("bars_history must exceed trend_window by at least 50 bars")
        if self.strategy != "trend_voltarget":
            raise ValueError(f"unknown strategy {self.strategy!r} (available: trend_voltarget)")

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> AgentConfig:
        section = dict(get_config_value(config, "agent", {}) or {})
        section.setdefault("symbol", get_config_value(config, "trading.symbol", "SPY"))
        unknown = set(section) - set(cls.__dataclass_fields__)
        if unknown:
            raise ValueError(f"unknown agent settings: {sorted(unknown)}")
        return cls(**section)

    @property
    def state_path(self) -> Path:
        path = Path(self.state_dir)
        return path if path.is_absolute() else get_project_root() / path

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class Credentials:
    api_key: str
    secret_key: str
    paper: bool

    def __repr__(self) -> str:  # never show secrets in logs or tracebacks
        return f"Credentials(api_key=***, secret_key=***, paper={self.paper})"


def read_env_file(path: Path) -> dict[str, str]:
    """Parse simple ``KEY=value`` lines; ignores blanks and ``#`` comments."""
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, value = line.split("=", 1)
        key = key.strip().removeprefix("export ").strip()
        values[key] = value.strip().strip('"').strip("'")
    return values


def load_env(path: Path | None = None) -> dict[str, str]:
    """``.env`` values, overridden by real environment variables of the same name."""
    merged = read_env_file(path or get_project_root() / ".env")
    merged.update({k: v for k, v in os.environ.items() if k in merged or k.startswith("ALPACA_")})
    for key in ("NOTIFY_WEBHOOK_URL",):
        if key in os.environ:
            merged[key] = os.environ[key]
    return merged


def load_credentials(env: dict[str, str]) -> Credentials:
    key, secret = env.get("ALPACA_API_KEY", ""), env.get("ALPACA_SECRET_KEY", "")
    if not key or not secret:
        raise RuntimeError(
            "ALPACA_API_KEY and ALPACA_SECRET_KEY are not set (put them in .env; see .env.example)"
        )
    paper = env.get("ALPACA_PAPER", "true").strip().lower() not in {"false", "0", "no"}
    return Credentials(key, secret, paper)
