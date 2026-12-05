"""
Configuration loading.

Values come from ``config/config.yaml`` if it exists, else
``config/config.example.yaml``, merged over the defaults below (so a partial
file only needs the keys it changes).
"""

from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import yaml

from .paths import get_project_root

DEFAULT_CONFIG: dict[str, Any] = {
    "trading": {
        "symbol": "SPY",
        "timeframe": "D1",
        "lookback_days": 10000,  # more than SPY has (1993-): keep all history
    },
    "features": {
        "horizon_days": 5,
    },
    "model": {
        "n_estimators": 100,
        "learning_rate": 0.05,
        "train_ratio": 0.8,
        "random_state": 42,
        "max_depth": 3,
    },
    "backtest": {
        "initial_capital": 100.0,
        "commission_rate": 0.001,  # 0.1% per position change
        "slippage": 0.0001,  # 0.01% per position change
        "execution": "next_open",  # or "close"
    },
    "evaluation": {
        "min_train_years": 5,  # history required before the first walk-forward test year
        "first_test_year": None,  # None = earliest year with enough training history
        "trend_window": 200,  # moving-average window of the trend baseline
    },
}


def load_config(config_path: Path | str | None = None) -> dict[str, Any]:
    """
    Load configuration merged over ``DEFAULT_CONFIG``.

    Args:
        config_path: Explicit YAML file. If None, uses ``config/config.yaml``
            or ``config/config.example.yaml`` under the project root, or only
            the defaults if neither exists.

    Raises:
        FileNotFoundError: If an explicit ``config_path`` does not exist.
    """
    if config_path is not None:
        path = Path(config_path)
        if not path.exists():
            raise FileNotFoundError(f"Config file not found: {path}")
    else:
        config_dir = get_project_root() / "config"
        candidates = [config_dir / "config.yaml", config_dir / "config.example.yaml"]
        path = next((p for p in candidates if p.exists()), None)

    user: dict[str, Any] = {}
    if path is not None:
        with open(path, encoding="utf-8") as f:
            user = yaml.safe_load(f) or {}
    return _merge(DEFAULT_CONFIG, user)


def get_config_value(config: dict[str, Any], key_path: str, default: Any = None) -> Any:
    """Read a value by dotted path, e.g. ``get_config_value(cfg, "model.train_ratio")``."""
    value: Any = config
    for key in key_path.split("."):
        if isinstance(value, dict) and key in value:
            value = value[key]
        else:
            return default
    return value


def _merge(default: dict[str, Any], user: dict[str, Any]) -> dict[str, Any]:
    result = copy.deepcopy(default)
    for key, value in user.items():
        if isinstance(result.get(key), dict) and isinstance(value, dict):
            result[key] = _merge(result[key], value)
        else:
            result[key] = value
    return result


class Settings:
    """Typed view of the config values the commands use."""

    def __init__(self, config: dict[str, Any]) -> None:
        def g(key: str, default: Any) -> Any:
            return get_config_value(config, key, default)

        self.symbol: str = str(g("trading.symbol", "SPY"))
        self.lookback: int = int(g("trading.lookback_days", 10000))
        self.horizon: int = int(g("features.horizon_days", 5))
        self.train_ratio: float = float(g("model.train_ratio", 0.8))
        self.n_estimators: int = int(g("model.n_estimators", 100))
        self.learning_rate: float = float(g("model.learning_rate", 0.05))
        self.random_state: int = int(g("model.random_state", 42))
        self.max_depth: int = int(g("model.max_depth", 3))
        self.cost: float = float(g("backtest.commission_rate", 0.001)) + float(
            g("backtest.slippage", 0.0001)
        )
        self.execution: str = str(g("backtest.execution", "next_open"))
        self.min_train_years: float = float(g("evaluation.min_train_years", 5))
        first = g("evaluation.first_test_year", None)
        self.first_test_year: int | None = int(first) if first is not None else None
        self.trend_window: int = int(g("evaluation.trend_window", 200))

    @property
    def model_params(self) -> dict[str, Any]:
        """Keyword arguments for ``model.make_model``."""
        return {
            "n_estimators": self.n_estimators,
            "learning_rate": self.learning_rate,
            "random_state": self.random_state,
            "max_depth": self.max_depth,
        }

    @property
    def model_name(self) -> str:
        return f"xgboost_{self.symbol.lower()}_v1"

    @classmethod
    def load(cls, config_path: Path | str | None = None) -> Settings:
        """Load config (see ``load_config``) and wrap it."""
        return cls(load_config(config_path))
