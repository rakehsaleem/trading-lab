"""
Strategy: how much of the capital to hold, from completed daily bars.

``trend_voltarget`` is the rule the improvement study validated as a risk
control (E1b, "TR_voltarget"): long only when the close is above its 200-day
average, sized so expected volatility is about 15% a year, never above 100%.
It is computed with the same functions the study used.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Any

import pandas as pd

from ..baselines import trend_signal
from ..sizing import ewma_vol_forecast, vol_target_weight
from .config import AgentConfig


@dataclass(frozen=True)
class Decision:
    bar_date: str  # date of the completed daily bar the decision uses
    close: float
    sma: float
    trend_on: bool
    vol_forecast: float
    vol_weight: float
    target_weight: float  # fraction of capital to hold, 0..1

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def decide(bars: pd.DataFrame, cfg: AgentConfig) -> Decision:
    """
    Target weight for the next session from the last completed bar in ``bars``.

    Raises:
        ValueError: If there is not enough history for the trend and volatility estimates.
    """
    needed = cfg.trend_window + cfg.vol_span
    if len(bars) < needed:
        raise ValueError(f"need at least {needed} daily bars, got {len(bars)}")
    close = bars["close"].astype(float).reset_index(drop=True)
    trend = trend_signal(close, cfg.trend_window)
    weight = vol_target_weight(close, cfg.target_vol, cfg.vol_span, cap=1.0)
    vol = ewma_vol_forecast(close, cfg.vol_span)
    sma = close.rolling(cfg.trend_window).mean()
    target = float(trend.iloc[-1] * weight.iloc[-1])
    if not 0.0 <= target <= 1.0:
        raise ValueError(f"target weight {target} outside [0, 1]")
    return Decision(
        bar_date=str(pd.Timestamp(bars["time"].iloc[-1]).tz_convert("America/New_York").date()),
        close=float(close.iloc[-1]),
        sma=float(sma.iloc[-1]),
        trend_on=bool(trend.iloc[-1]),
        vol_forecast=float(vol.iloc[-1]),
        vol_weight=float(weight.iloc[-1]),
        target_weight=target,
    )


def rule_weights(close: pd.Series, cfg: AgentConfig) -> pd.Series:
    """Target weight on every day (the rule ``decide`` applies to the last bar)."""
    return trend_signal(close, cfg.trend_window) * vol_target_weight(
        close, cfg.target_vol, cfg.vol_span, cap=1.0
    )


def banded(weights: pd.Series, band: float) -> pd.Series:
    """
    Weights the agent actually holds when it skips changes smaller than ``band``.

    A full exit is always taken, as in ``runner.plan_trade``. (The agent applies the band to
    whole shares and dollars; in weight terms it is the same rule.)
    """
    out, cur = [], 0.0
    for t in weights.to_numpy(float):
        if (t == 0 and cur > 0) or abs(t - cur) >= band:
            cur = t
        out.append(cur)
    return pd.Series(out, index=weights.index)
