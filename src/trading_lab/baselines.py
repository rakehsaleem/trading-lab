"""
Simple rule-based baselines that a model must beat to be worth anything.
"""

from __future__ import annotations

import pandas as pd


def trend_signal(close: pd.Series, window: int = 200) -> pd.Series:
    """
    Trend-following rule: be long when the close is above its simple moving average.

    ``signal_t = 1 if close_t > mean(close_{t-window+1..t}) else 0``. Uses only
    data up to ``t``. Until ``window`` bars exist the signal is 0 (flat).

    This is the classic "200-day moving average" rule; it aims to sit out long
    bear markets rather than to predict next week's direction.
    """
    sma = close.rolling(window, min_periods=window).mean()
    return (close > sma).astype(int)


def always_long(index: pd.Index) -> pd.Series:
    """Signal that is always 1: buy-and-hold run through the same simulator and costs."""
    return pd.Series(1, index=index, dtype=int)
