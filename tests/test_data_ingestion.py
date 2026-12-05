"""Data validation, yfinance normalisation and partial-bar handling."""

import pandas as pd
import pytest

from trading_lab.data import DataValidationError, validate_ohlcv
from trading_lab.ingestion import drop_incomplete_bar, normalize_yfinance


def test_valid_frame_passes(ohlcv: pd.DataFrame) -> None:
    assert validate_ohlcv(ohlcv) is ohlcv


@pytest.mark.parametrize(
    "corrupt",
    [
        lambda d: d.drop(columns=["volume"]),
        lambda d: d.iloc[::-1].reset_index(drop=True),
        lambda d: pd.concat([d, d.tail(1)], ignore_index=True),
        lambda d: d.assign(close=d["close"].where(d.index != 10)),
        lambda d: d.assign(low=d["low"].where(d.index != 10, -1.0)),
        lambda d: d.assign(volume=d["volume"].where(d.index != 10, -5.0)),
    ],
    ids=["missing-col", "unsorted", "duplicate", "nan-close", "negative-price", "negative-volume"],
)
def test_invalid_frames_raise(ohlcv: pd.DataFrame, corrupt) -> None:
    with pytest.raises(DataValidationError):
        validate_ohlcv(corrupt(ohlcv))


def test_normalize_yfinance_shape() -> None:
    idx = pd.DatetimeIndex(
        pd.date_range("2024-01-02", periods=3, tz="America/New_York"), name="Date"
    )
    hist = pd.DataFrame(
        {
            "Open": [1.0, 2, 3],
            "High": [1.5, 2.5, 3.5],
            "Low": [0.5, 1.5, 2.5],
            "Close": [1.2, 2.2, 3.2],
            "Volume": [10, 20, 30],
            "Dividends": 0.0,
            "Stock Splits": 0.0,
        },
        index=idx,
    )
    df = normalize_yfinance(hist, num_bars=2)
    assert list(df.columns) == ["time", "open", "high", "low", "close", "volume"]
    assert len(df) == 2 and str(df["time"].dt.tz) == "UTC"
    assert df["close"].tolist() == [2.2, 3.2]


def _bars_ending(day: str) -> pd.DataFrame:
    t = pd.date_range(end=pd.Timestamp(day, tz="America/New_York"), periods=3).tz_convert("UTC")
    return pd.DataFrame({"time": t, "close": [1.0, 2.0, 3.0]})


def test_partial_bar_dropped_during_session() -> None:
    bars = _bars_ending("2026-12-04")
    now = pd.Timestamp("2026-12-04 11:30", tz="America/New_York")
    assert len(drop_incomplete_bar(bars, now=now)) == 2


def test_complete_bar_kept_after_close() -> None:
    bars = _bars_ending("2026-12-04")
    now = pd.Timestamp("2026-12-04 16:30", tz="America/New_York")
    assert len(drop_incomplete_bar(bars, now=now)) == 3
    weekend = pd.Timestamp("2026-12-05 10:00", tz="America/New_York")
    assert len(drop_incomplete_bar(bars, now=weekend)) == 3
