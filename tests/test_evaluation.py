"""Walk-forward folds, baselines and calibration."""

import numpy as np
import pandas as pd
import pytest
from conftest import make_ohlcv

from trading_lab.baselines import always_long, trend_signal
from trading_lab.evaluation import calibration_table, walk_forward, yearly_folds
from trading_lab.features import build_dataset

PARAMS = {"n_estimators": 20, "learning_rate": 0.1, "random_state": 0, "max_depth": 2}


@pytest.fixture(scope="module")
def dataset() -> pd.DataFrame:
    return build_dataset(make_ohlcv(2600, seed=7), horizon_days=5)


def test_folds_are_yearly_expanding_and_embargoed(dataset: pd.DataFrame) -> None:
    folds = yearly_folds(dataset["time"], embargo=5, min_train_rows=500)
    years = pd.DatetimeIndex(dataset["time"]).tz_convert("America/New_York").year
    assert len(folds) >= 5
    for prev, fold in zip(folds, folds[1:], strict=False):
        assert fold.test_year == prev.test_year + 1
        assert len(fold.train_rows) > len(prev.train_rows)  # expanding window
    for fold in folds:
        assert set(years[fold.test_rows]) == {fold.test_year}
        assert fold.train_rows.max() + 5 < fold.test_rows.min()  # embargo gap
        assert len(fold.train_rows) >= 500


def test_first_test_year_and_too_little_history(dataset: pd.DataFrame) -> None:
    folds = yearly_folds(dataset["time"], 5, 500, first_test_year=2022)
    assert folds[0].test_year == 2022
    assert yearly_folds(dataset["time"], 5, min_train_rows=10**6) == []


def test_trend_signal_is_causal_and_correct() -> None:
    close = pd.Series(make_ohlcv(400)["close"])
    sig = trend_signal(close, window=50)
    assert (sig.iloc[:49] == 0).all()  # no average yet
    expected = (close > close.rolling(50).mean()).astype(int)
    pd.testing.assert_series_equal(sig.iloc[49:], expected.iloc[49:])
    changed = close.copy()
    changed.iloc[300:] *= 2
    pd.testing.assert_series_equal(trend_signal(changed, 50).iloc[:300], sig.iloc[:300])
    assert always_long(close.index).eq(1).all()


def test_calibration_table() -> None:
    rng = np.random.default_rng(0)
    p = pd.Series(rng.uniform(0, 1, 5000))
    y = pd.Series((rng.uniform(0, 1, 5000) < p).astype(int))  # perfectly calibrated
    t = calibration_table(p, y, bins=10)
    assert len(t) == 10 and t["rows"].sum() == 5000
    assert (t["observed_up_rate"] - t["mean_predicted"]).abs().max() < 0.06


def test_walk_forward_every_test_row_is_out_of_sample(dataset: pd.DataFrame) -> None:
    wf = walk_forward(dataset, 5, PARAMS, cost_per_change=0.001, min_train_rows=500)
    first_test = wf.daily["time"].iloc[0]
    assert wf.daily["prob_up"].notna().all()
    assert len(wf.daily) == wf.folds["test_rows"].sum()
    assert wf.daily["time"].is_monotonic_increasing
    assert set(wf.strategies.index) == {"model", "trend_sma200", "buy_hold"}
    assert wf.summary["folds"] == len(wf.folds)
    # Yearly returns compound to the total return of each strategy
    for name in wf.strategies.index:
        total = (1 + wf.folds[f"return_{name}"]).prod() - 1
        assert total == pytest.approx(wf.strategies.loc[name, "total_return"])
    assert first_test.tz_convert("America/New_York").month == 1


def test_walk_forward_detects_a_real_edge() -> None:
    """Plant a feature that predicts the target; walk-forward must find skill."""
    raw = make_ohlcv(2600, seed=11)
    ds = build_dataset(raw, horizon_days=5)
    rng = np.random.default_rng(0)
    noisy_truth = np.where(rng.uniform(size=len(ds)) < 0.8, ds["target"], 1 - ds["target"])
    ds["rsi_14"] = noisy_truth * 50 + rng.normal(0, 5, len(ds))  # leaky by construction
    wf = walk_forward(ds, 5, PARAMS, cost_per_change=0.0, min_train_rows=500)
    assert wf.summary["accuracy"] > 0.75
    assert wf.summary["folds_beating_always_up"] == wf.summary["folds"]
    assert wf.summary["brier_skill"] > 0.2


def test_walk_forward_needs_enough_history(dataset: pd.DataFrame) -> None:
    with pytest.raises(ValueError, match="No walk-forward folds"):
        walk_forward(dataset, 5, PARAMS, 0.001, min_train_rows=10**6)
