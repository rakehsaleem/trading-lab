"""
Alternative targets (E4) and volatility-targeted sizing (E1b).

Targets look forward by construction; each is NaN wherever its future is not
yet known, so those rows are never used for training.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252


def forward_log_return(close: pd.Series, horizon: int) -> pd.Series:
    """ln(close_{t+h} / close_t); NaN for the last ``horizon`` rows."""
    return np.log(close.shift(-horizon) / close)


def target_direction(close: pd.Series, horizon: int) -> pd.Series:
    """1 if close_{t+h} > close_t else 0 (the baseline target)."""
    fwd = forward_log_return(close, horizon)
    return (fwd > 0).astype(float).where(fwd.notna())


def target_large_drop(close: pd.Series, horizon: int, threshold: float = -0.02) -> pd.Series:
    """1 if the ``horizon``-day simple return is below ``threshold`` (E4a)."""
    ret = close.shift(-horizon) / close - 1
    return (ret < threshold).astype(float).where(ret.notna())


def target_triple_barrier(
    close: pd.Series, horizon: int, daily_vol: pd.Series, k: float = 1.0
) -> pd.Series:
    """
    Triple-barrier label (E4b).

    Barriers at ``close_t * exp(±k * daily_vol_t * sqrt(horizon))``. Walking forward
    over the next ``horizon`` closes: 1 if the upper barrier is hit first, 0 if the
    lower one is, otherwise the sign of the ``horizon``-day return. NaN when the
    future or the volatility is unknown.
    """
    c = close.to_numpy(dtype=float)
    vol = daily_vol.to_numpy(dtype=float)
    n = len(c)
    out = np.full(n, np.nan)
    for t in range(n - horizon):
        if not np.isfinite(vol[t]) or vol[t] <= 0:
            continue
        width = k * vol[t] * np.sqrt(horizon)
        up, down = c[t] * np.exp(width), c[t] * np.exp(-width)
        label = float(c[t + horizon] > c[t])
        for j in range(t + 1, t + horizon + 1):
            if c[j] >= up:
                label = 1.0
                break
            if c[j] <= down:
                label = 0.0
                break
        out[t] = label
    return pd.Series(out, index=close.index)


def target_vol_adjusted_return(close: pd.Series, horizon: int, daily_vol: pd.Series) -> pd.Series:
    """Forward log return divided by expected vol over the horizon (E4c regression target)."""
    return forward_log_return(close, horizon) / (daily_vol * np.sqrt(horizon))


def ewma_vol_forecast(close: pd.Series, span: int = 20) -> pd.Series:
    """Annualized EWMA volatility of daily log returns, using data up to t."""
    r = np.log(close).diff()
    return np.sqrt((r**2).ewm(span=span, min_periods=span).mean() * TRADING_DAYS)


def vol_target_weight(
    close: pd.Series, target_vol: float = 0.15, span: int = 20, cap: float = 1.0
) -> pd.Series:
    """
    Position size that aims for ``target_vol`` annualized volatility (E1b).

    ``weight_t = min(target_vol / forecast_vol_t, cap)``; 0 until a forecast exists.
    """
    forecast = ewma_vol_forecast(close, span)
    return (target_vol / forecast).clip(upper=cap).fillna(0.0)
