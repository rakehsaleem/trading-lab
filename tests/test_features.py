"""Leakage and correctness checks for src/features/feature_engineering.py."""

import numpy as np
import pandas as pd
import pytest

from src.features.feature_engineering import (
    FEATURE_COLUMNS,
    WARMUP_BARS,
    add_target,
    build_dataset,
    compute_features,
)


def test_features_do_not_use_future_rows(ohlcv: pd.DataFrame) -> None:
    """Changing bars after t must leave every feature at rows <= t bit-for-bit identical."""
    t = 250
    perturbed = ohlcv.copy()
    rng = np.random.default_rng(1)
    for col in ["open", "high", "low", "close", "volume"]:
        perturbed.loc[t + 1 :, col] *= rng.uniform(0.5, 1.5, len(perturbed) - t - 1)

    base = compute_features(ohlcv)[FEATURE_COLUMNS].iloc[: t + 1]
    pert = compute_features(perturbed)[FEATURE_COLUMNS].iloc[: t + 1]
    pd.testing.assert_frame_equal(base, pert, check_exact=True)


def test_features_are_scale_free(ohlcv: pd.DataFrame) -> None:
    """Multiplying all prices by a constant (e.g. a dividend adjustment) leaves features unchanged."""
    scaled = ohlcv.copy()
    scaled[["open", "high", "low", "close"]] *= 3.7
    a = compute_features(ohlcv)[FEATURE_COLUMNS]
    b = compute_features(scaled)[FEATURE_COLUMNS]
    pd.testing.assert_frame_equal(a, b, check_exact=False, rtol=1e-9, atol=1e-12)


def test_target_is_nan_when_future_unknown(ohlcv: pd.DataFrame) -> None:
    horizon = 5
    out = add_target(ohlcv, horizon)
    assert out["target"].iloc[-horizon:].isna().all()
    assert out["target"].iloc[:-horizon].notna().all()
    expected = (ohlcv["close"].shift(-horizon) > ohlcv["close"]).astype(float).iloc[:-horizon]
    pd.testing.assert_series_equal(out["target"].iloc[:-horizon], expected, check_names=False)


def test_build_dataset_drops_warmup_and_unlabeled_rows(ohlcv: pd.DataFrame) -> None:
    horizon = 5
    ds = build_dataset(ohlcv, horizon)
    assert ds["time"].iloc[0] >= ohlcv["time"].iloc[WARMUP_BARS]
    assert ds["time"].iloc[-1] == ohlcv["time"].iloc[-horizon - 1]
    assert not ds[FEATURE_COLUMNS + ["target"]].isna().any().any()
    assert set(ds["target"].unique()) <= {0, 1}


def test_missing_column_raises(ohlcv: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="volume"):
        compute_features(ohlcv.drop(columns=["volume"]))
