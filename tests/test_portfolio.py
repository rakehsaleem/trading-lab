"""Tests for the multi-stock portfolio engine, signals and point-in-time universe."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trading_lab.backtest import strategy_returns
from trading_lab.research.portfolio import (
    eligible,
    equal_weight,
    momentum_12_1,
    month_end_dates,
    reversal_1m,
    simulate_portfolio,
    top_n_weights,
)
from trading_lab.research.universe import (
    is_ended,
    member_prices,
    membership_matrix,
    price_column,
    yahoo_symbol,
)


def prices(n: int = 600, k: int = 4, seed: int = 0) -> tuple[pd.DataFrame, pd.DataFrame]:
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2010-01-01", periods=n)
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0.0003, 0.015, (n, k)), axis=0)),
        index=idx,
        columns=[f"S{i}" for i in range(k)],
    )
    open_ = close.shift(1) * (1 + rng.normal(0, 0.003, (n, k)))
    open_.iloc[0] = close.iloc[0]
    return open_, close


def test_single_stock_matches_the_validated_backtest() -> None:
    open_, close = prices(k=1)
    sig_date = close.index[10]
    targets = pd.DataFrame({"S0": [1.0]}, index=[sig_date])
    got = simulate_portfolio(targets, open_, close, cost=0.0011).returns

    signal = pd.Series((close.index >= sig_date).astype(float), index=close.index)
    ref = strategy_returns(close["S0"], signal, 0.0011, open_["S0"], "next_open")["return"]
    np.testing.assert_allclose(got.to_numpy(), ref.to_numpy(), atol=1e-12)


def test_weights_drift_and_rebalance_costs() -> None:
    idx = pd.bdate_range("2020-01-01", periods=4)
    close = pd.DataFrame({"A": [100, 100, 200, 200], "B": [100, 100, 100, 100.0]}, index=idx)
    open_ = close.shift(1).fillna(close)
    targets = pd.DataFrame({"A": [0.5], "B": [0.5]}, index=[idx[0]])
    res = simulate_portfolio(targets, open_, close, cost=0.01)
    # Day 1: buy 100% of capital -> cost 1%. Day 2: A doubles -> +50%.
    assert res.returns.iloc[1] == pytest.approx(-0.01)
    assert res.returns.iloc[2] == pytest.approx(0.5)
    assert res.turnover.iloc[0] == pytest.approx(1.0)

    # Rebalance back to 50/50 after A doubled: weights were 2/3, 1/3 -> trade 1/3 of capital.
    targets2 = pd.DataFrame({"A": [0.5, 0.5], "B": [0.5, 0.5]}, index=[idx[0], idx[2]])
    res2 = simulate_portfolio(targets2, open_, close, cost=0.01)
    assert res2.turnover.iloc[1] == pytest.approx(1 / 3)


def test_missing_prices_are_treated_as_flat_and_bad_ticks_ignored() -> None:
    open_, close = prices(n=50, k=2)
    close.iloc[20, 0] = np.nan
    close.iloc[30, 1] = close.iloc[29, 1] * 50  # bad tick: +4900%
    targets = pd.DataFrame({"S0": [0.5], "S1": [0.5]}, index=[close.index[5]])
    res = simulate_portfolio(targets, open_, close, cost=0.0)
    assert res.returns.abs().max() < 0.2
    assert np.isfinite(res.returns).all()


def test_signals_do_not_look_ahead() -> None:
    _, close = prices(n=400)
    future = close.copy()
    future.iloc[300:] *= 3.0
    for fn in (momentum_12_1, reversal_1m):
        pd.testing.assert_frame_equal(fn(close).iloc[:300], fn(future).iloc[:300])


def test_top_n_and_equal_weight_respect_eligibility() -> None:
    idx = pd.bdate_range("2020-01-01", periods=3)
    score = pd.DataFrame({"A": [3, 3, 3], "B": [2, 2, 2], "C": [1, 1, 1.0]}, index=idx)
    ok = pd.DataFrame({"A": [True, False, True], "B": True, "C": True}, index=idx)
    w = top_n_weights(score, ok, idx, n=2)
    assert w.loc[idx[0]].to_dict() == {"A": 0.5, "B": 0.5, "C": 0.0}
    assert w.loc[idx[1]].to_dict() == {"A": 0.0, "B": 0.5, "C": 0.5}
    assert equal_weight(ok, idx).loc[idx[1]].sum() == pytest.approx(1.0)


def test_eligibility_needs_membership_and_history() -> None:
    _, close = prices(n=400, k=2)
    members = pd.DataFrame(True, index=close.index, columns=close.columns)
    members.loc[:, "S1"] = False
    ok = eligible(close, members, history=273)
    assert not ok["S1"].any()
    assert not ok["S0"].iloc[:272].any() and ok["S0"].iloc[300:].all()


def test_month_end_dates() -> None:
    idx = pd.bdate_range("2021-01-01", "2021-03-31")
    assert list(month_end_dates(idx).strftime("%Y-%m-%d")) == [
        "2021-01-29",
        "2021-02-26",
        "2021-03-31",
    ]


def test_membership_is_point_in_time() -> None:
    rows = pd.Series(
        [frozenset({"A", "B"}), frozenset({"A", "C"})],
        index=pd.DatetimeIndex(["2020-01-01", "2020-01-10"]),
    )
    dates = pd.DatetimeIndex(["2019-12-31", "2020-01-02", "2020-01-10", "2020-02-01"])
    m = membership_matrix(rows, dates)
    assert not m.loc["2019-12-31"].any()
    assert m.loc["2020-01-02"].to_dict() == {"A": True, "B": True, "C": False}
    assert m.loc["2020-01-10"].to_dict() == {"A": True, "B": False, "C": True}


def test_ticker_helpers_and_renames() -> None:
    assert yahoo_symbol("BRK.B") == "BRK-B"
    assert is_ended("AAL-199702") and not is_ended("AAPL")
    available = {"META", "AAPL"}
    assert price_column("FB", available) == "META"
    assert price_column("AAPL", available) == "AAPL"
    assert price_column("AAL-199702", {"AAL-199702"}) is None  # ended: never matched
    assert price_column("CELG", available) is None  # acquired: missing


def test_member_prices_merges_renamed_symbols() -> None:
    idx = pd.bdate_range("2022-06-01", periods=10)
    rows = pd.Series(
        [frozenset({"FB", "AAPL"}), frozenset({"META", "AAPL"})],
        index=pd.DatetimeIndex(["2022-06-01", "2022-06-09"]),
    )
    close = pd.DataFrame({"META": 1.0, "AAPL": 2.0, "XYZ": 3.0}, index=idx)
    members, px = member_prices(rows, {"close": close})
    assert list(members.columns) == ["AAPL", "META"]
    assert members["META"].all() and members["AAPL"].all()
    assert list(px["close"].columns) == ["AAPL", "META"]
