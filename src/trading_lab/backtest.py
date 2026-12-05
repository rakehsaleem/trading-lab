"""
Vectorised long/flat backtest without look-ahead.

Timing convention (daily bars):

- The signal for bar ``t`` is computed from data known at the close of ``t``.
- It sets the position held from close ``t`` to close ``t+1``.
- So the position during bar ``t`` is the previous bar's signal:
  ``position_t = signal_{t-1}``, and the strategy earns ``position_t * r_t``
  where ``r_t = close_t / close_{t-1} - 1``.
- Each change in position costs ``cost_per_change`` (commission + slippage)
  as a fraction of equity, charged on the bar the new position starts.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .features import FEATURE_COLUMNS
from .split import chronological_split

TRADING_DAYS_PER_YEAR = 252


def simulate(close: pd.Series, signal: pd.Series, cost_per_change: float) -> pd.DataFrame:
    """
    Simulate a long/flat strategy.

    Args:
        close: Close prices, oldest first.
        signal: 1 = be long after this bar's close, 0 = be flat. Same index as ``close``.
        cost_per_change: Fractional cost per position change (e.g. 0.0011).

    Returns:
        DataFrame with daily_return, position, position_change, cost,
        strategy_return, buy_hold_return and the two equity curves (start = 1.0).
    """
    if not close.index.equals(signal.index):
        raise ValueError("close and signal must share the same index")
    out = pd.DataFrame(index=close.index)
    out["daily_return"] = close.pct_change().fillna(0.0)
    out["position"] = signal.shift(1).fillna(0).astype(int)
    first = out["position"].iloc[0] if len(out) else 0
    out["position_change"] = out["position"].diff().abs().fillna(first)
    out["cost"] = out["position_change"] * cost_per_change
    out["strategy_return"] = out["position"] * out["daily_return"] - out["cost"]
    out["buy_hold_return"] = out["daily_return"]
    out["strategy_equity"] = (1 + out["strategy_return"]).cumprod()
    out["buy_hold_equity"] = (1 + out["buy_hold_return"]).cumprod()
    return out


def sharpe_ratio(returns: pd.Series, periods_per_year: int = TRADING_DAYS_PER_YEAR) -> float:
    """Annualised Sharpe ratio, risk-free rate 0: ``mean / std * sqrt(periods)``."""
    std = returns.std()
    # Constant returns give a tiny non-zero std from float rounding; treat as zero
    if len(returns) < 2 or np.isnan(std) or std < 1e-12:
        return 0.0
    return float(returns.mean() / std * np.sqrt(periods_per_year))


def max_drawdown(equity: pd.Series) -> float:
    """Largest peak-to-trough fall of an equity curve, as a negative fraction."""
    peak = equity.cummax()
    return float((equity / peak - 1).min())


def summarize(frame: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Total return, CAGR, Sharpe and max drawdown for the strategy and buy-and-hold."""
    years = len(frame) / TRADING_DAYS_PER_YEAR
    out: dict[str, dict[str, float]] = {}
    for label, ret, eq in [
        ("strategy", "strategy_return", "strategy_equity"),
        ("buy_hold", "buy_hold_return", "buy_hold_equity"),
    ]:
        total = float(frame[eq].iloc[-1] - 1)
        out[label] = {
            "total_return": total,
            "cagr": float((1 + total) ** (1 / years) - 1) if years > 0 else 0.0,
            "sharpe": sharpe_ratio(frame[ret]),
            "max_drawdown": max_drawdown(frame[eq]),
        }
    out["strategy"]["trades"] = float(frame["position_change"].sum())
    out["strategy"]["time_in_market"] = float(frame["position"].mean())
    return out


@dataclass
class BacktestResult:
    frame: pd.DataFrame
    metrics: dict[str, dict[str, float]]


def run_backtest(
    dataset: pd.DataFrame,
    model: Any,
    horizon_days: int,
    train_ratio: float,
    cost_per_change: float,
) -> BacktestResult:
    """
    Backtest ``model`` on the out-of-sample split of ``dataset``.

    Uses the same ``chronological_split`` as training, so only rows the model
    never saw are traded.
    """
    _, test_df = chronological_split(dataset, train_ratio=train_ratio, embargo=horizon_days)
    signal = pd.Series(model.predict(test_df[FEATURE_COLUMNS]), index=test_df.index).astype(int)
    frame = simulate(test_df["close"], signal, cost_per_change)
    frame.insert(0, "time", test_df["time"])
    frame.insert(1, "close", test_df["close"])
    frame.insert(2, "signal", signal)
    return BacktestResult(frame=frame, metrics=summarize(frame))
