"""Accounting and timing invariants of the backtest."""

import numpy as np
import pandas as pd
import pytest

from trading_lab.backtest import max_drawdown, sharpe_ratio, simulate


def test_position_uses_previous_signal() -> None:
    close = pd.Series([100.0, 110.0, 99.0, 108.9])
    signal = pd.Series([1, 0, 1, 1])
    f = simulate(close, signal, cost_per_change=0.0)
    assert f["position"].tolist() == [0, 1, 0, 1]
    # Day 1: long, earns +10%; day 2: flat; day 3: long, earns +10%
    assert f["strategy_equity"].iloc[-1] == pytest.approx(1.1 * 1.1)


def test_perfect_foresight_signal_cannot_capture_same_day_move() -> None:
    """A signal equal to today's own return sign must not earn today's return."""
    rng = np.random.default_rng(0)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 500))))
    same_day_up = (close.pct_change() > 0).astype(int)
    f = simulate(close, same_day_up, cost_per_change=0.0)
    lookahead_equity = (1 + same_day_up * close.pct_change().fillna(0)).prod()
    assert lookahead_equity > 5  # a same-bar backtest would show a huge fake gain
    assert f["strategy_equity"].iloc[-1] < lookahead_equity / 5


def test_costs_charged_per_position_change() -> None:
    close = pd.Series([100.0] * 6)  # flat prices: only costs move equity
    signal = pd.Series([1, 1, 0, 1, 0, 0])
    f = simulate(close, signal, cost_per_change=0.01)
    # positions: 0,1,1,0,1,0 -> changes on bars 1,3,4,5
    assert f["position_change"].sum() == 4
    assert f["strategy_equity"].iloc[-1] == pytest.approx(0.99**4)


def test_always_long_matches_buy_and_hold_after_entry() -> None:
    close = pd.Series([100.0, 101.0, 99.0, 102.0])
    f = simulate(close, pd.Series([1, 1, 1, 1]), cost_per_change=0.0)
    assert f["strategy_equity"].iloc[-1] == pytest.approx(f["buy_hold_equity"].iloc[-1])


def test_mismatched_index_raises() -> None:
    with pytest.raises(ValueError):
        simulate(pd.Series([1.0, 2.0]), pd.Series([1, 1], index=[5, 6]), 0.0)


def test_metrics() -> None:
    assert max_drawdown(pd.Series([1.0, 1.2, 0.9, 1.3])) == pytest.approx(0.9 / 1.2 - 1)
    assert sharpe_ratio(pd.Series([0.01] * 10)) == 0.0  # zero variance
    r = pd.Series([0.01, -0.005, 0.02, 0.0])
    assert sharpe_ratio(r) == pytest.approx(r.mean() / r.std() * np.sqrt(252))


# --- next-open execution and extra metrics ---------------------------------

from trading_lab.backtest import performance, sortino_ratio, strategy_returns  # noqa: E402


def test_next_open_splits_overnight_and_intraday_moves() -> None:
    open_ = pd.Series([100.0, 105.0, 99.0, 100.0])
    close = pd.Series([100.0, 110.0, 100.0, 101.0])
    signal = pd.Series([1, 0, 1, 1])  # long from open of bar 1, flat from open of bar 2, ...
    r = strategy_returns(close, signal, 0.0, open_, execution="next_open")
    assert r["position"].tolist() == [0, 1, 0, 1]
    # bar 1: enter at open 105, close 110 -> intraday only
    assert r["return"].iloc[1] == pytest.approx(110 / 105 - 1)
    # bar 2: held overnight 110 -> 99, exit at open
    assert r["return"].iloc[2] == pytest.approx(99 / 110 - 1)
    # bar 3: enter at open 100, close 101
    assert r["return"].iloc[3] == pytest.approx(101 / 100 - 1)


def test_next_open_cannot_capture_the_overnight_gap_it_reacts_to() -> None:
    """A signal at close t cannot earn the gap into open t+1 if it was flat before."""
    open_ = pd.Series([100.0, 120.0, 120.0])
    close = pd.Series([100.0, 120.0, 120.0])
    r = strategy_returns(close, pd.Series([1, 1, 1]), 0.0, open_, execution="next_open")
    # Signal at close 0 enters at open 1 (=120), so the 100 -> 120 gap is missed
    assert (1 + r["return"]).prod() == pytest.approx(1.0)
    c = strategy_returns(close, pd.Series([1, 1, 1]), 0.0, execution="close")
    assert (1 + c["return"]).prod() == pytest.approx(1.2)  # optimistic close execution gets it


def test_next_open_equals_close_execution_when_position_is_unchanged() -> None:
    rng = np.random.default_rng(3)
    close = pd.Series(100 * np.exp(np.cumsum(rng.normal(0, 0.01, 50))))
    open_ = close.shift(1).fillna(close.iloc[0]) * (1 + rng.normal(0, 0.003, 50))
    always = pd.Series(1, index=close.index)
    a = strategy_returns(close, always, 0.0, open_, "next_open")["return"].iloc[2:]
    b = strategy_returns(close, always, 0.0, open_, "close")["return"].iloc[2:]
    pd.testing.assert_series_equal(a, b)


def test_next_open_requires_open_prices() -> None:
    with pytest.raises(ValueError):
        strategy_returns(pd.Series([1.0, 2.0]), pd.Series([1, 1]), 0.0, None, "next_open")
    with pytest.raises(ValueError):
        strategy_returns(pd.Series([1.0, 2.0]), pd.Series([1, 1]), 0.0, None, "at_noon")


def test_sortino_and_calmar() -> None:
    r = pd.Series([0.02, -0.01, 0.01, -0.02])
    downside = np.sqrt((0.01**2 + 0.02**2) / 4)
    assert sortino_ratio(r) == pytest.approx(r.mean() / downside * np.sqrt(252))
    assert sortino_ratio(pd.Series([0.01, 0.02])) == 0.0  # no losses
    m = performance(r, pd.Series([1, 1, 0, 1]))
    assert m["calmar"] == pytest.approx(m["cagr"] / abs(m["max_drawdown"]))
    assert m["exposure"] == pytest.approx(0.75)
    assert m["turnover"] == pytest.approx(3 / (4 / 252))  # 3 changes (incl. entry) per year


def test_max_drawdown_counts_loss_on_first_day() -> None:
    assert max_drawdown(pd.Series([0.9, 1.0])) == pytest.approx(-0.1)
