"""
Loading, validating and saving OHLCV and processed datasets.
"""

from __future__ import annotations

import warnings
from datetime import datetime
from pathlib import Path

import pandas as pd

from .paths import data_dir, find_latest_file

OHLCV_COLUMNS = ["time", "open", "high", "low", "close", "volume"]


class DataValidationError(ValueError):
    """Raised when OHLCV data breaks a hard rule."""


def validate_ohlcv(df: pd.DataFrame, require_positive: bool = True) -> pd.DataFrame:
    """
    Check an OHLCV frame before it enters the pipeline.

    Hard rules (raise ``DataValidationError``):
    - all columns in ``OHLCV_COLUMNS`` present
    - timestamps strictly increasing (sorted, no duplicates)
    - no missing open/high/low/close
    - all prices > 0 (skipped when ``require_positive`` is False, e.g. for yields), volume >= 0

    Soft rule (warn): ``low <= open, close <= high`` within 0.1%. Adjusted
    Yahoo data occasionally breaks this by rounding.

    Returns:
        The same frame, for chaining.
    """
    missing = [c for c in OHLCV_COLUMNS if c not in df.columns]
    if missing:
        raise DataValidationError(f"Missing columns: {missing}")
    if df.empty:
        raise DataValidationError("No rows")
    if not df["time"].is_monotonic_increasing or df["time"].duplicated().any():
        raise DataValidationError("Timestamps must be strictly increasing")
    prices = df[["open", "high", "low", "close"]]
    if prices.isna().any().any():
        raise DataValidationError("Missing price values")
    if require_positive and (prices <= 0).any().any():
        raise DataValidationError("Non-positive prices")
    if (df["volume"] < 0).any():
        raise DataValidationError("Negative volume")

    tol = 1e-3
    bad = (df["low"] > df[["open", "close"]].min(axis=1) * (1 + tol)) | (
        df["high"] < df[["open", "close"]].max(axis=1) * (1 - tol)
    )
    if bad.any():
        warnings.warn(f"{int(bad.sum())} bars have open/close outside high/low", stacklevel=2)
    return df


def _read_csv(path: Path) -> pd.DataFrame:
    df = pd.read_csv(path)
    for name in ("date", "Date"):
        if "time" not in df.columns and name in df.columns:
            df = df.rename(columns={name: "time"})
    if "time" in df.columns:
        df["time"] = pd.to_datetime(df["time"], utc=True)
        df = df.sort_values("time").reset_index(drop=True)
    return df


def raw_path_for(symbol: str, when: datetime | None = None) -> Path:
    """Path for a new raw file: ``data/raw/<SYMBOL>_D1_<YYYYMMDD_HHMMSS>.csv``."""
    stamp = (when or datetime.now()).strftime("%Y%m%d_%H%M%S")
    return data_dir("raw") / f"{symbol.upper()}_D1_{stamp}.csv"


def save_raw(df: pd.DataFrame, symbol: str) -> Path:
    """Validate and save fetched bars to a new timestamped file in data/raw."""
    validate_ohlcv(df)
    path = raw_path_for(symbol)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def load_raw_data(symbol: str = "SPY", filename: str | None = None) -> pd.DataFrame:
    """
    Load raw OHLCV bars from data/raw.

    Args:
        symbol: Used to pick the newest ``<SYMBOL>*.csv`` when filename is None.
        filename: A specific file in data/raw, or an absolute path.

    Raises:
        FileNotFoundError: If no matching file exists.
    """
    if filename:
        path = Path(filename)
        if not path.is_absolute():
            path = data_dir("raw") / filename
    else:
        path = find_latest_file(data_dir("raw"), f"{symbol.upper()}*.csv")
    if path is None or not path.exists():
        raise FileNotFoundError(
            f"No raw data for {symbol} in {data_dir('raw')}. Run `trading-lab fetch` first."
        )
    return validate_ohlcv(_read_csv(path)[OHLCV_COLUMNS])


def processed_path_for(symbol: str) -> Path:
    """``data/processed/<symbol>_featured.csv``."""
    return data_dir("processed") / f"{symbol.lower()}_featured.csv"


def save_processed(df: pd.DataFrame, symbol: str) -> Path:
    path = processed_path_for(symbol)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)
    return path


def load_processed_data(symbol: str = "SPY") -> pd.DataFrame:
    """Load the processed feature dataset written by ``trading-lab features``."""
    path = processed_path_for(symbol)
    if not path.exists():
        raise FileNotFoundError(f"{path} not found. Run `trading-lab features` first.")
    return _read_csv(path)
