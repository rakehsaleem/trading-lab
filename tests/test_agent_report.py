"""Tests for the paper-trading report."""

from __future__ import annotations

import datetime as dt

import pandas as pd
import pytest
from test_agent import MONDAY_PREOPEN, uptrend

from trading_lab.agent.broker import SimBroker
from trading_lab.agent.config import AgentConfig
from trading_lab.agent.ledger import Ledger
from trading_lab.agent.report import (
    build_report,
    fill_slippage,
    format_report,
    missed_sessions,
)
from trading_lab.agent.strategy import banded, decide, rule_weights


def test_rule_weights_match_decide_and_band_rules() -> None:
    bars = uptrend()
    cfg = AgentConfig()
    close = pd.Series(bars["close"].to_numpy())
    assert rule_weights(close, cfg).iloc[-1] == pytest.approx(decide(bars, cfg).target_weight)
    w = pd.Series([0.0, 0.5, 0.52, 0.6, 0.0, 0.01])
    assert banded(w, 0.05).tolist() == [0.0, 0.5, 0.5, 0.6, 0.0, 0.0]


def test_missed_sessions_ignores_dry_runs() -> None:
    days = pd.DatetimeIndex(["2026-12-01", "2026-12-02", "2026-12-03"])
    records = [
        {"session": "2026-12-01", "status": "submitted"},
        {"session": "2026-12-02", "status": "no_trade", "dry_run": True},
        {"session": "2026-12-03", "status": "error"},
    ]
    assert missed_sessions(records, days) == ["2026-12-02", "2026-12-03"]


def test_fill_slippage_sign() -> None:
    bars = uptrend()
    day = pd.Timestamp(bars["time"].iloc[-1]).tz_convert("America/New_York")
    opening = float(bars["open"].iloc[-1])
    orders = [
        {"side": "buy", "filled_avg_price": opening * 1.001, "filled_at": day.isoformat()},
        {"side": "sell", "filled_avg_price": opening * 1.001, "filled_at": day.isoformat()},
        {"side": "buy", "filled_avg_price": None, "filled_at": None},
    ]
    s = fill_slippage(orders, bars)
    assert [round(x["slippage"], 6) for x in s] == [0.001, -0.001]


def test_report_end_to_end(tmp_path) -> None:
    bars = uptrend("2026-12-04")
    cfg = AgentConfig(state_dir=str(tmp_path))
    ledger = Ledger(tmp_path)
    for day, status in [
        ("2026-11-30", "submitted"),
        ("2026-12-01", "no_trade"),
        ("2026-12-03", "error"),
    ]:
        ledger.append(
            {
                "session": day,
                "status": status,
                "symbol": "SPY",
                "message": "x",
                "decision": {"target_weight": 0.8},
            }
        )
    history = pd.Series(
        [100_000.0, 100_500.0, 101_000.0, 100_800.0, 101_200.0],
        index=pd.DatetimeIndex(
            ["2026-11-30", "2026-12-01", "2026-12-02", "2026-12-03", "2026-12-04"]
        ),
    )
    broker = SimBroker(
        now=MONDAY_PREOPEN, positions={"SPY": 100.0}, equity=101_200.0, history=history
    )
    rep = build_report(cfg, broker, ledger, bars)
    assert rep["start"] == "2026-11-30"
    assert rep["actual"]["return"] == pytest.approx(0.012)
    assert rep["missed_sessions"] == ["2026-12-02", "2026-12-03", "2026-12-04"]
    assert rep["runs"] == {"submitted": 1, "no_trade": 1, "error": 1}
    assert rep["position"]["target_weight"] == 0.8
    assert "tracking_gap" in rep and "spy_hold" in rep
    text = format_report(rep)
    assert "Missed sessions: 3" in text and "Problem 2026-12-03" in text

    with pytest.raises(ValueError, match="no paper runs"):
        build_report(cfg, broker, Ledger(tmp_path / "empty"), bars)
    assert build_report(cfg, broker, ledger, bars, start=dt.date(2026, 12, 2))["start"] == (
        "2026-12-02"
    )
