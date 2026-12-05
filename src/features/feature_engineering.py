"""
Shared, causal feature engineering for the Trading Lab project.

Both training (build_features notebook) and inference (predict notebook) call
the functions in this module, so the features a model sees in production are
computed by exactly the same code as the features it was trained on.

Design rules
------------
1. **Causal only.** Every feature at row ``t`` uses data from rows ``<= t``.
   Nothing here may call ``shift`` with a negative period except ``add_target``.
2. **Scale-free.** Features are returns, ratios or bounded oscillators rather
   than raw price levels. Raw levels (close, EMA, ATR in dollars) are
   non-stationary: SPY trades far above its training range in any recent test
   window, and tree models cannot extrapolate beyond the values they were
   trained on. Ratios are also invariant to the dividend/split adjustment
   factor that Yahoo applies retroactively, so a feature computed today matches
   the same feature computed from a later download.
3. **The target is NaN when the future is unknown**, so the last ``horizon``
   rows can never be silently labelled as "down".
"""

from __future__ import annotations

from typing import List

import numpy as np
import pandas as pd
import ta

# Order matters: models are trained and served with exactly this column order.
FEATURE_COLUMNS: List[str] = [
    "ret_1",
    "ret_5",
    "ret_20",
    "rsi_14",
    "close_ema20",
    "close_ema50",
    "ema20_ema50",
    "atr_pct",
    "hl_range",
    "vol_ratio_20",
    "realized_vol_20",
]

# Rows dropped at the start of the history. EMAs are seeded with the first
# price (adjust=False), so the earliest values depend on where the download
# happened to start. After ~100 bars the seed's weight in EMA(50) is < 2%.
WARMUP_BARS: int = 100

REQUIRED_OHLCV: List[str] = ["open", "high", "low", "close", "volume"]


def compute_features(ohlcv: pd.DataFrame) -> pd.DataFrame:
    """
    Compute causal, scale-free technical features from OHLCV bars.

    Mathematical definitions (``c`` = close, ``h`` = high, ``l`` = low,
    ``v`` = volume, all at bar ``t``):

    - ``ret_k``           = ln(c_t / c_{t-k})                    for k in {1, 5, 20}
    - ``rsi_14``          = 100 - 100 / (1 + RS), RS = Wilder-smoothed avg gain /
                            avg loss over 14 bars (bounded 0-100)
    - ``close_ema20``     = c_t / EMA20_t - 1   (distance from short trend)
    - ``close_ema50``     = c_t / EMA50_t - 1   (distance from long trend)
    - ``ema20_ema50``     = EMA20_t / EMA50_t - 1 (trend slope / crossover state)
    - ``atr_pct``         = ATR14_t / c_t       (volatility as a fraction of price)
    - ``hl_range``        = (h_t - l_t) / c_t   (intraday range)
    - ``vol_ratio_20``    = v_t / mean(v_{t-19..t}) - 1 (relative volume)
    - ``realized_vol_20`` = std(ret_1 over last 20 bars) (daily realized volatility)

    Args:
        ohlcv: DataFrame with columns open, high, low, close, volume, sorted
            oldest-first. Other columns (e.g. ``time``) are kept unchanged.

    Returns:
        A copy of ``ohlcv`` with the columns in ``FEATURE_COLUMNS`` added.
        Early rows contain NaN until each indicator has enough history.

    Raises:
        ValueError: If a required OHLCV column is missing.
    """
    missing = [c for c in REQUIRED_OHLCV if c not in ohlcv.columns]
    if missing:
        raise ValueError(f"Missing required columns: {missing}")

    df = ohlcv.copy()
    close = df["close"].astype(float)
    high = df["high"].astype(float)
    low = df["low"].astype(float)
    volume = df["volume"].astype(float)

    log_close = np.log(close)
    df["ret_1"] = log_close.diff(1)
    df["ret_5"] = log_close.diff(5)
    df["ret_20"] = log_close.diff(20)

    df["rsi_14"] = ta.momentum.RSIIndicator(close=close, window=14).rsi()

    ema20 = ta.trend.EMAIndicator(close=close, window=20).ema_indicator()
    ema50 = ta.trend.EMAIndicator(close=close, window=50).ema_indicator()
    df["close_ema20"] = close / ema20 - 1.0
    df["close_ema50"] = close / ema50 - 1.0
    df["ema20_ema50"] = ema20 / ema50 - 1.0

    atr = ta.volatility.AverageTrueRange(
        high=high, low=low, close=close, window=14
    ).average_true_range()
    # ta fills the first `window` ATR values with 0 instead of NaN; treat them as unknown.
    atr = atr.where(atr > 0)
    df["atr_pct"] = atr / close

    df["hl_range"] = (high - low) / close

    vol_mean_20 = volume.rolling(20, min_periods=20).mean()
    df["vol_ratio_20"] = volume / vol_mean_20.where(vol_mean_20 > 0) - 1.0

    df["realized_vol_20"] = df["ret_1"].rolling(20, min_periods=20).std()

    return df


def add_target(df: pd.DataFrame, horizon_days: int) -> pd.DataFrame:
    """
    Add the binary classification target.

    ``target_t = 1`` if ``close_{t+horizon} > close_t``, ``0`` if not, and
    ``NaN`` when ``close_{t+horizon}`` is not yet known (the last ``horizon``
    rows). This is the only place in the pipeline that looks forward in time.

    Args:
        df: DataFrame with a ``close`` column, sorted oldest-first.
        horizon_days: Number of bars ahead the target looks.

    Returns:
        A copy of ``df`` with a float ``target`` column (1.0 / 0.0 / NaN).
    """
    if horizon_days < 1:
        raise ValueError("horizon_days must be >= 1")
    out = df.copy()
    future_close = out["close"].shift(-horizon_days)
    target = (future_close > out["close"]).astype(float)
    out["target"] = target.where(future_close.notna())
    return out


def build_dataset(ohlcv: pd.DataFrame, horizon_days: int) -> pd.DataFrame:
    """
    Build the training dataset: features + target, with unusable rows removed.

    Removes the first ``WARMUP_BARS`` rows, rows with any NaN feature, and the
    final rows whose target is unknown.

    Args:
        ohlcv: Raw OHLCV bars sorted oldest-first.
        horizon_days: Target horizon in bars.

    Returns:
        DataFrame with the original columns, ``FEATURE_COLUMNS`` and ``target``
        (as int), indexed 0..n-1.
    """
    df = add_target(compute_features(ohlcv), horizon_days)
    df = df.iloc[WARMUP_BARS:]
    df = df.dropna(subset=FEATURE_COLUMNS + ["target"]).reset_index(drop=True)
    df["target"] = df["target"].astype(int)
    return df
