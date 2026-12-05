"""Tests for the intraday strategies on hand-built sessions with known answers."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from trading_lab.research.intraday import (
    buy_and_hold,
    gap_down_fade,
    intraday_hold,
    intraday_momentum,
    opening_range_breakout,
    overnight,
    session_length,
)


def market() -> tuple[pd.DataFrame, pd.DataFrame]:
    """Three sessions; the second is a half day (09:30-13:00)."""
    dates = pd.DatetimeIndex(["2024-01-02", "2024-01-03", "2024-01-04"])
    days = pd.DataFrame(
        {
            "open": [100.0, 101.0, 98.0],
            "close": [100.5, 102.0, 99.0],
            "session_open": ["09:30", "09:30", "09:30"],
            "session_close": ["16:00", "13:00", "16:00"],
        },
        index=dates,
    )
    days["prev_close"] = days["close"].shift(1)
    rows = []
    for d, n, base in zip(dates, [390, 210, 390], [100.0, 101.0, 98.0], strict=True):
        for t in range(n):
            px = base + 0.01 * t  # steadily rising during every session
            rows.append(
                {"date": d, "t": t, "open": px, "high": px + 0.005, "low": px - 0.005, "close": px}
            )
    minutes = pd.DataFrame(rows)
    # Session 3: a spike above the opening range high at t=100.
    m3 = (minutes["date"] == dates[2]) & (minutes["t"] == 100)
    minutes.loc[m3, ["open", "high"]] = [99.5, 99.6]
    return days, minutes


def test_session_length_handles_half_days() -> None:
    days, _ = market()
    assert session_length(days).tolist() == [390, 210, 390]


def test_overnight_and_daytime_add_up_to_buy_and_hold() -> None:
    days, _ = market()
    on, day = overnight(days, 0.0), intraday_hold(days, 0.0)
    bh = buy_and_hold(days)
    np.testing.assert_allclose(((1 + on) * (1 + day) - 1).iloc[1:], bh.iloc[1:])
    assert overnight(days, 0.0002).iloc[1] == pytest.approx(101 / 100.5 - 1 - 0.0004)


def test_intraday_momentum_trades_only_after_an_up_start() -> None:
    days, minutes = market()
    r = intraday_momentum(days, minutes, cost=0.0)
    # Session 1 has no previous close: no trade.
    assert r.iloc[0] == 0.0
    # Session 2: price at t=30 is 101.30 > previous close 100.5: buy at t=180 (half day: 210-30).
    assert r.iloc[1] == pytest.approx(102.0 / (101 + 0.01 * 180) - 1)
    # Session 3: price at t=30 is 98.30 < previous close 102: no trade.
    assert r.iloc[2] == 0.0


def test_opening_range_breakout_fills_at_the_range_high() -> None:
    days, minutes = market()
    r = opening_range_breakout(days, minutes, cost=0.0)
    # Steadily rising prices break the range at t=30 (high 100.305 > range high 100.295).
    range_high = 100 + 0.01 * 29 + 0.005
    first_after = 100 + 0.01 * 30
    assert r.iloc[0] == pytest.approx(100.5 / max(first_after, range_high) - 1)
    assert (r != 0).all()


def test_gap_down_fade() -> None:
    days, _ = market()
    r = gap_down_fade(days, cost=0.0001)
    # Session 3 opens at 98 after closing at 102: a -3.9% gap -> trade.
    assert r.iloc[2] == pytest.approx(99 / 98 - 1 - 0.0002)
    assert r.iloc[1] == 0.0
