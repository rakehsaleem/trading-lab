"""
Volatility-targeted position sizing.

Used by the improvement study (E1b) and by the paper agent, so both size
positions with exactly the same rule.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def ewma_vol_forecast(close: pd.Series, span: int = 20) -> pd.Series:
    """Annualized EWMA volatility of daily log returns, using data up to t."""
    r = np.log(close).diff()
    return np.sqrt((r**2).ewm(span=span, min_periods=span).mean() * TRADING_DAYS)


def vol_target_weight(
    close: pd.Series, target_vol: float = 0.15, span: int = 20, cap: float = 1.0
) -> pd.Series:
    """
    Position size that aims for ``target_vol`` annualized volatility.

    ``weight_t = min(target_vol / forecast_vol_t, cap)``; 0 until a forecast exists.
    """
    forecast = ewma_vol_forecast(close, span)
    return (target_vol / forecast).clip(upper=cap).fillna(0.0)
