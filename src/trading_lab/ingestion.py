"""
Market data ingestion from Yahoo Finance (yfinance).

Prices are split- and dividend-adjusted (yfinance default). Adjustment
rescales history by a constant factor, which does not affect the scale-free
features in ``trading_lab.features``.
"""

from __future__ import annotations

import pandas as pd

from .data import OHLCV_COLUMNS, validate_ohlcv

MARKET_TZ = "America/New_York"
MARKET_CLOSE_HOUR = 16


def fetch_daily_bars(
    symbol: str, num_bars: int | None = None, require_positive: bool = True
) -> pd.DataFrame:
    """
    Download daily OHLCV bars for ``symbol``.

    Args:
        symbol: Ticker, e.g. ``"SPY"``.
        num_bars: Keep only the most recent ``num_bars`` bars; None keeps all.
        require_positive: Reject non-positive prices. Set False for interest-rate series
            (e.g. ``^IRX``), which can legitimately be zero or negative.

    Returns:
        Validated DataFrame with columns ``OHLCV_COLUMNS``, oldest first, ``time`` in UTC.

    Raises:
        RuntimeError: If no data is returned (bad ticker, network failure).
    """
    import yfinance as yf  # imported lazily: network library, not needed for offline use

    hist = yf.Ticker(symbol).history(period="max", interval="1d")
    if hist is None or hist.empty:
        raise RuntimeError(f"No data returned for {symbol} (check the ticker and network)")
    return normalize_yfinance(hist, num_bars, require_positive)


def normalize_yfinance(
    hist: pd.DataFrame, num_bars: int | None = None, require_positive: bool = True
) -> pd.DataFrame:
    """Convert a ``yfinance`` history frame to the project's OHLCV format."""
    df = hist.reset_index()
    df = df.rename(columns={df.columns[0]: "time"})
    df = df.rename(columns={c: c.lower() for c in df.columns if isinstance(c, str)})
    df = df[OHLCV_COLUMNS].copy()
    df["time"] = pd.to_datetime(df["time"], utc=True)
    df = df.sort_values("time").reset_index(drop=True)
    if num_bars is not None and len(df) > num_bars:
        df = df.tail(num_bars).reset_index(drop=True)
    return validate_ohlcv(df, require_positive=require_positive)


def drop_incomplete_bar(df: pd.DataFrame, now: pd.Timestamp | None = None) -> pd.DataFrame:
    """
    Drop the last bar if it is today's and the market has not closed yet.

    Models are trained on completed daily bars; a mid-session bar has a
    partial high/low/close/volume and would give a different feature row.

    Args:
        df: OHLCV frame with tz-aware ``time``.
        now: Current time (for testing); defaults to the real clock.
    """
    if df.empty:
        return df
    now_ny = (now or pd.Timestamp.now(tz="UTC")).tz_convert(MARKET_TZ)
    last_day = df["time"].iloc[-1].tz_convert(MARKET_TZ).date()
    if last_day == now_ny.date() and now_ny.hour < MARKET_CLOSE_HOUR:
        return df.iloc[:-1].reset_index(drop=True)
    return df
