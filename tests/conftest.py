"""Shared pytest fixtures."""

import numpy as np
import pandas as pd
import pytest


@pytest.fixture
def ohlcv() -> pd.DataFrame:
    """Deterministic synthetic daily OHLCV bars (random walk), 400 rows."""
    rng = np.random.default_rng(0)
    n = 400
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n)))
    open_ = close * (1 + rng.normal(0, 0.002, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.003, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.003, n)))
    volume = rng.integers(50_000_000, 150_000_000, n).astype(float)
    time = pd.bdate_range("2020-01-01", periods=n, tz="UTC")
    return pd.DataFrame(
        {"time": time, "open": open_, "high": high, "low": low, "close": close, "volume": volume}
    )


def make_ohlcv(n: int, seed: int = 0) -> pd.DataFrame:
    """Synthetic random-walk bars of any length (for end-to-end tests)."""
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(0.0003, 0.01, n)))
    open_ = close * (1 + rng.normal(0, 0.002, n))
    high = np.maximum(open_, close) * (1 + np.abs(rng.normal(0, 0.003, n)))
    low = np.minimum(open_, close) * (1 - np.abs(rng.normal(0, 0.003, n)))
    volume = rng.integers(50_000_000, 150_000_000, n).astype(float)
    time = pd.bdate_range("2015-01-01", periods=n, tz="UTC")
    return pd.DataFrame(
        {"time": time, "open": open_, "high": high, "low": low, "close": close, "volume": volume}
    )


@pytest.fixture
def project_root(tmp_path, monkeypatch):
    """An empty project root (data/, models/, config/) used via TRADING_LAB_ROOT."""
    for d in ["data/raw", "data/processed", "models", "config"]:
        (tmp_path / d).mkdir(parents=True)
    monkeypatch.setenv("TRADING_LAB_ROOT", str(tmp_path))
    return tmp_path
