"""Leakage and correctness checks for the study's research code."""

import numpy as np
import pandas as pd
import pytest
from conftest import make_ohlcv

from trading_lab.research import harness as H
from trading_lab.research.extra_features import (
    calendar_features,
    macro_features,
    volatility_features,
)
from trading_lab.research.study_data import trading_date
from trading_lab.research.targets_sizing import (
    target_large_drop,
    target_triple_barrier,
    vol_target_weight,
)

EXT_COLS = ["^VIX", "^VIX3M", "^TNX", "^IRX", "DX-Y.NYB", "HYG", "LQD", "RSP"]


def _ext(n: int, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    data = {c: 20 * np.exp(np.cumsum(rng.normal(0, 0.02, n))) for c in EXT_COLS}
    return pd.DataFrame(data)


def _perturb_after(df: pd.DataFrame, t: int, seed: int = 1) -> pd.DataFrame:
    out = df.copy()
    rng = np.random.default_rng(seed)
    num = out.select_dtypes("number").columns
    out.loc[t + 1 :, num] = out.loc[t + 1 :, num] * rng.uniform(
        0.5, 1.5, (len(out) - t - 1, len(num))
    )
    return out


@pytest.mark.parametrize("builder", ["vol", "macro"])
def test_extra_features_are_causal(builder: str) -> None:
    bars, ext, t = make_ohlcv(400), _ext(400), 300
    fn = volatility_features if builder == "vol" else macro_features
    base = fn(bars["close"], ext).iloc[: t + 1]
    pert = fn(_perturb_after(bars, t)["close"], _perturb_after(ext, t)).iloc[: t + 1]
    pd.testing.assert_frame_equal(base, pert)


def test_calendar_features() -> None:
    times = pd.Series(
        pd.bdate_range("2024-01-02", "2024-02-09", tz="America/New_York").tz_convert("UTC")
    )
    cal = calendar_features(times).set_index(trading_date(times).dt.date)
    # Jan 31 is the last trading day; Feb 1, 2, 5 are the first three of February
    tom = cal["turn_of_month"]
    assert tom.loc[pd.Timestamp("2024-01-31").date()] == 1
    assert tom.loc[pd.Timestamp("2024-02-05").date()] == 1
    assert tom.loc[pd.Timestamp("2024-02-06").date()] == 0
    assert cal.loc[pd.Timestamp("2024-01-30").date(), "turn_of_month"] == 0
    assert cal.loc[pd.Timestamp("2024-02-05").date(), "day_of_week"] == 0


def test_matrix_profile_features_are_causal() -> None:
    pytest.importorskip("stumpy")
    from trading_lab.research.extra_features import matrix_profile_features

    bars, t = make_ohlcv(300), 220
    base = matrix_profile_features(bars["close"], windows=(20,)).iloc[: t + 1]
    pert = matrix_profile_features(_perturb_after(bars, t)["close"], windows=(20,)).iloc[: t + 1]
    pd.testing.assert_frame_equal(base, pert, check_exact=False, rtol=1e-9)
    assert base["mp_discord_20"].notna().sum() > 100


def test_external_series_align_as_of(tmp_path, monkeypatch) -> None:
    """An external value dated after a SPY bar must never appear on that bar."""
    from trading_lab.research import study_data as SD

    monkeypatch.setattr(SD, "study_dir", lambda: tmp_path)
    monkeypatch.setattr(SD, "EXTERNAL", ["^VIX"])
    vix_dates = pd.to_datetime(["2024-01-02", "2024-01-04"]).tz_localize("America/New_York")
    pd.DataFrame({"time": vix_dates.tz_convert("UTC"), "close": [10.0, 30.0]}).to_csv(
        tmp_path / "VIX.csv", index=False
    )
    spy_times = pd.Series(
        pd.to_datetime(["2024-01-02", "2024-01-03", "2024-01-04"])
        .tz_localize("America/New_York")
        .tz_convert("UTC")
    )
    out = SD.load_external_closes(spy_times)
    assert out["^VIX"].tolist() == [10.0, 10.0, 30.0]  # Jan 3 uses Jan 2's value, not Jan 4's


def test_targets() -> None:
    close = pd.Series([100.0, 101, 103, 99, 97, 96, 98, 102, 104, 105])
    drop = target_large_drop(close, 3, -0.02)
    assert drop.iloc[2] == 1.0  # 103 -> 96 is -6.8%
    assert drop.iloc[-3:].isna().all()
    vol = pd.Series(0.01, index=close.index)
    tb = target_triple_barrier(close, 3, vol, k=1.0)  # barriers at about ±1.7%
    assert tb.iloc[0] == 1.0  # 100 -> 103 hits the upper barrier first
    assert tb.iloc[2] == 0.0  # 103 -> 99 hits the lower barrier first
    assert tb.iloc[-3:].isna().all()


def test_vol_target_weight() -> None:
    close = make_ohlcv(300)["close"]
    w = vol_target_weight(close, target_vol=0.15, span=20, cap=1.0)
    assert (w >= 0).all() and (w <= 1).all()
    assert (w.iloc[:19] == 0).all()
    calm = vol_target_weight(pd.Series(100 * np.exp(np.cumsum(np.full(300, 0.0001)))))
    assert calm.iloc[-1] == 1.0  # tiny volatility -> capped at fully invested


def test_bootstrap_and_verdict() -> None:
    rng = np.random.default_rng(0)
    a = pd.Series(rng.normal(0.0005, 0.01, 3000))
    same = H.bootstrap_sharpe_diff(a, a, samples=200)
    assert same == {"point": 0.0, "lo": 0.0, "hi": 0.0}
    better = H.bootstrap_sharpe_diff(a + 0.002, a, samples=200)
    assert better["lo"] > 0 and better["lo"] < better["point"] < better["hi"]
    assert H.verdict(better, -0.2, -0.3) == "helpful"
    assert H.verdict({"point": 0.1, "lo": -0.1, "hi": 0.3}, -0.2, -0.3) == "promising"
    assert H.verdict({"point": 0.1, "lo": -0.1, "hi": 0.3}, -0.4, -0.3, auc=0.51) == "not helpful"
    assert H.verdict({"point": -0.1, "lo": -0.3, "hi": 0.1}, -0.1, -0.3) == "not helpful"


def test_walk_forward_predict_respects_mask_and_years() -> None:
    from trading_lab.features import FEATURE_COLUMNS, build_dataset
    from trading_lab.research.models import xgb_classifier

    ds = build_dataset(make_ohlcv(2600, seed=3), 5)
    mask = pd.Series(np.arange(len(ds)) % 2 == 0, index=ds.index)
    p = H.walk_forward_predict(
        ds,
        FEATURE_COLUMNS,
        "target",
        lambda: xgb_classifier(n_estimators=10),
        train_mask=mask,
        first_test_year=2020,
        min_train_rows=500,
    )
    first_test = int(p.values.first_valid_index())
    assert pd.Timestamp(ds.loc[first_test, "time"]).tz_convert("America/New_York").year == 2020
    assert p.values.iloc[first_test:].notna().all()
    # Training used only masked rows (about half of the rows before 2020, minus embargo)
    assert p.folds["train_rows"].iloc[0] == pytest.approx((first_test - 5) / 2, abs=1)
