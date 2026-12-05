"""
Frozen data snapshot for the study: SPY plus external market series.

``snapshot()`` downloads once into ``data/study/`` and never overwrites, so every
experiment (including ones resumed after a crash) sees identical data.
"""

from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from ..data import validate_ohlcv
from ..ingestion import fetch_daily_bars
from ..paths import get_project_root

SPY = "SPY"
EXTERNAL = ["^VIX", "^VIX3M", "^TNX", "^IRX", "DX-Y.NYB", "HYG", "LQD", "RSP"]
RATES = {"^TNX", "^IRX"}  # yields: may be zero or negative
MARKET_TZ = "America/New_York"


def study_dir() -> Path:
    return get_project_root() / "data" / "study"


def _file_name(ticker: str) -> str:
    return ticker.replace("^", "").replace(".", "_").replace("-", "_") + ".csv"


def snapshot(tickers: list[str] | None = None) -> dict[str, Path]:
    """Download each ticker's full daily history once; existing files are kept."""
    out = {}
    study_dir().mkdir(parents=True, exist_ok=True)
    for ticker in tickers or [SPY, *EXTERNAL]:
        path = study_dir() / _file_name(ticker)
        if not path.exists():
            bars = fetch_daily_bars(ticker, require_positive=ticker not in RATES)
            bars.to_csv(path, index=False)
        out[ticker] = path
    return out


def file_hashes() -> dict[str, str]:
    """Short SHA-256 of every snapshot file, recorded in each result for reproducibility."""
    return {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest()[:12]
        for p in sorted(study_dir().glob("*.csv"))
    }


def _read(ticker: str) -> pd.DataFrame:
    df = pd.read_csv(study_dir() / _file_name(ticker))
    df["time"] = pd.to_datetime(df["time"], utc=True)
    return df


def trading_date(times: pd.Series) -> pd.Series:
    """Calendar date of each bar in New York time (bars from different sources align on it)."""
    return (
        pd.DatetimeIndex(times)
        .tz_convert(MARKET_TZ)
        .normalize()
        .tz_localize(None)
        .to_series(index=times.index)
    )


def load_spy() -> pd.DataFrame:
    return validate_ohlcv(_read(SPY))


def load_external_closes(spy_times: pd.Series) -> pd.DataFrame:
    """
    External closes aligned to SPY bars, as of each SPY date.

    Each column holds the latest close dated on or before the SPY bar's date
    (forward fill), and NaN before the series begins. No value from a later
    date can appear on an earlier SPY bar.
    """
    spy_dates = trading_date(spy_times)
    out = pd.DataFrame(index=spy_times.index)
    for ticker in EXTERNAL:
        ext = _read(ticker)
        series = pd.Series(ext["close"].to_numpy(), index=trading_date(ext["time"]).to_numpy())
        series = series[~series.index.duplicated(keep="last")].sort_index()
        aligned = series.reindex(series.index.union(spy_dates.to_numpy())).ffill()
        out[ticker] = aligned.reindex(spy_dates.to_numpy()).to_numpy()
    return out
