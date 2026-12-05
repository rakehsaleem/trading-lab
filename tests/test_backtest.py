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
