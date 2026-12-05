"""Tests for the trading agent: strategy, order planning, safety rules and the run loop."""

from __future__ import annotations

import datetime as dt
import json
import urllib.parse

import numpy as np
import pandas as pd
import pytest
from conftest import make_ohlcv

from trading_lab.agent import commands
from trading_lab.agent.broker import SimBroker
from trading_lab.agent.config import AgentConfig, Credentials, load_credentials, read_env_file
from trading_lab.agent.ledger import Ledger
from trading_lab.agent.notify import Notifier
from trading_lab.agent.runner import choose_time_in_force, plan_trade, run_once, session_date
from trading_lab.agent.strategy import decide
from trading_lab.baselines import trend_signal
from trading_lab.cli import main
from trading_lab.sizing import vol_target_weight

NY = "America/New_York"
# Monday 2026-12-07, 08:45 New York: before the open, so the session is that Monday and the
# last completed bar must be Friday 2026-12-04.
MONDAY_PREOPEN = pd.Timestamp("2026-12-07 08:45", tz=NY).tz_convert("UTC")


def bars_ending(last_day: str, n: int = 400, drift: float = 0.0003, seed: int = 0) -> pd.DataFrame:
    """Synthetic daily bars stamped at midnight New York time, like Yahoo Finance's."""
    df = make_ohlcv(n, seed)
    if drift != 0.0003:
        rng = np.random.default_rng(seed)
        close = 100 * np.exp(np.cumsum(rng.normal(drift, 0.01, n)))
        df["close"] = close
        df["open"] = close
        df["high"] = close * 1.001
        df["low"] = close * 0.999
    days = pd.bdate_range(end=last_day, periods=n)
    df["time"] = days.tz_localize(NY).tz_convert("UTC")
    return df


def uptrend(last_day: str = "2026-12-04") -> pd.DataFrame:
    return bars_ending(last_day, drift=0.002)


def downtrend(last_day: str = "2026-12-04") -> pd.DataFrame:
    return bars_ending(last_day, drift=-0.002)


@pytest.fixture
def env(tmp_path):
    cfg = AgentConfig(state_dir=str(tmp_path / "state"))
    return cfg, Ledger(cfg.state_path), Notifier(None)


def loader(df: pd.DataFrame):
    return lambda symbol, n: df.copy()


# --- strategy -------------------------------------------------------------------------------


def test_decide_matches_the_study_rule() -> None:
    bars = bars_ending("2026-12-04")
    d = decide(bars, AgentConfig())
    close = bars["close"]
    expected = trend_signal(close, 200).iloc[-1] * vol_target_weight(close, 0.15, 20).iloc[-1]
    assert d.target_weight == pytest.approx(expected)
    assert d.bar_date == "2026-12-04"


def test_decide_trend_on_and_off() -> None:
    assert decide(uptrend(), AgentConfig()).trend_on
    off = decide(downtrend(), AgentConfig())
    assert not off.trend_on and off.target_weight == 0.0


def test_decide_needs_enough_history() -> None:
    with pytest.raises(ValueError, match="at least"):
        decide(bars_ending("2026-12-04", n=150), AgentConfig())


# --- order planning -------------------------------------------------------------------------


def test_plan_buys_whole_shares_toward_target() -> None:
    p = plan_trade(0.5, 100.0, 100_000, 0, 100_000, band=0.05, allow_buys=True)
    assert (p["side"], p["qty"], p["target_qty"]) == ("buy", 500, 500)


def test_plan_skips_small_changes_inside_band() -> None:
    p = plan_trade(0.52, 100.0, 100_000, 500, 100_000, band=0.05, allow_buys=True)
    assert p["side"] is None and "band" in p["reason"]


def test_plan_full_exit_ignores_band() -> None:
    p = plan_trade(0.0, 100.0, 100_000, 10, 99_000, band=0.05, allow_buys=True)
    assert (p["side"], p["qty"]) == ("sell", 10)


def test_plan_blocked_buy_and_cash_limit() -> None:
    assert plan_trade(1.0, 100.0, 100_000, 0, 100_000, 0.05, allow_buys=False)["side"] is None
    p = plan_trade(1.0, 100.0, 100_000, 0, 10_000, 0.05, allow_buys=True)
    assert p["side"] == "buy" and p["qty"] == 98  # 10,000 / (100 * 1.02)


def test_plan_never_sells_more_than_held() -> None:
    p = plan_trade(0.0, 100.0, 100_000, 7.6, 100_000, 0.05, allow_buys=True)
    assert (p["side"], p["qty"]) == ("sell", 7)


def test_time_in_force_and_session() -> None:
    at = lambda s: pd.Timestamp(s, tz=NY)  # noqa: E731
    assert choose_time_in_force(at("2026-12-07 08:45"), is_open=False) == "opg"
    assert choose_time_in_force(at("2026-12-07 09:29"), is_open=False) == "day"
    assert choose_time_in_force(at("2026-12-07 11:00"), is_open=True) == "day"
    assert choose_time_in_force(at("2026-12-07 17:00"), is_open=False) == "day"
    assert choose_time_in_force(at("2026-12-07 20:00"), is_open=False) == "opg"
    assert session_date(at("2026-12-07 11:00"), True, at("2026-12-08 09:30")) == dt.date(
        2026, 12, 7
    )
    assert session_date(at("2026-12-05 08:00"), False, at("2026-12-07 09:30")) == dt.date(
        2026, 12, 7
    )


# --- run loop -------------------------------------------------------------------------------


def test_run_places_one_opening_order_and_is_idempotent(env) -> None:
    cfg, ledger, notifier = env
    broker = SimBroker(now=MONDAY_PREOPEN)
    rec = run_once(cfg, broker, ledger, notifier, bars_loader=loader(uptrend()))
    assert rec["status"] == "submitted", rec["message"]
    assert rec["session"] == "2026-12-07"
    (order,) = broker.submitted
    assert order.side == "buy" and order.time_in_force == "opg" and order.qty > 0
    assert order.client_order_id == "tl-2026-12-07-SPY-buy"
    assert order.qty * rec["decision"]["close"] <= 100_000

    again = run_once(cfg, broker, ledger, notifier, bars_loader=loader(uptrend()))
    assert again["status"] == "skipped" and len(broker.submitted) == 1
    assert [r["status"] for r in ledger.records()] == ["submitted", "skipped"]


def test_dry_run_places_nothing_and_does_not_count(env) -> None:
    cfg, ledger, notifier = env
    broker = SimBroker(now=MONDAY_PREOPEN)
    rec = run_once(cfg, broker, ledger, notifier, bars_loader=loader(uptrend()), dry_run=True)
    assert rec["status"] == "dry_run" and "Would place BUY" in rec["message"]
    assert broker.submitted == []
    assert run_once(cfg, broker, ledger, notifier, bars_loader=loader(uptrend()))["status"] == (
        "submitted"
    )


def test_trend_off_sells_existing_position(env) -> None:
    cfg, ledger, notifier = env
    broker = SimBroker(now=MONDAY_PREOPEN, positions={"SPY": 40.0})
    rec = run_once(cfg, broker, ledger, notifier, bars_loader=loader(downtrend()))
    assert rec["status"] == "submitted"
    assert (broker.submitted[0].side, broker.submitted[0].qty) == ("sell", 40)


def test_kill_switch_halts_until_resumed(env) -> None:
    cfg, ledger, notifier = env
    broker = SimBroker(now=MONDAY_PREOPEN)
    ledger.kill("test")
    assert run_once(cfg, broker, ledger, notifier, bars_loader=loader(uptrend()))["status"] == (
        "halted"
    )
    assert broker.submitted == []
    assert ledger.resume()
    assert run_once(cfg, broker, ledger, notifier, bars_loader=loader(uptrend()))["status"] == (
        "submitted"
    )


def test_stale_data_is_an_error_and_places_nothing(env) -> None:
    cfg, ledger, notifier = env
    broker = SimBroker(now=MONDAY_PREOPEN)
    rec = run_once(cfg, broker, ledger, notifier, bars_loader=loader(uptrend("2026-12-03")))
    assert rec["status"] == "error" and "stale data" in rec["message"]
    assert broker.submitted == []


def test_daily_loss_blocks_buys_but_not_sells(env) -> None:
    cfg, ledger, notifier = env
    loss = dict(equity=95_000.0, last_equity=100_000.0, cash=95_000.0)
    broker = SimBroker(now=MONDAY_PREOPEN, **loss)
    rec = run_once(cfg, broker, ledger, notifier, bars_loader=loader(uptrend()))
    assert rec["status"] == "no_trade" and "risk limit" in rec["message"]
    assert rec["risk"]["breaches"]

    seller = SimBroker(now=MONDAY_PREOPEN, positions={"SPY": 40.0}, **loss)
    rec = run_once(
        cfg, seller, Ledger(cfg.state_path / "b"), notifier, bars_loader=loader(downtrend())
    )
    assert rec["status"] == "submitted" and seller.submitted[0].side == "sell"


def test_drawdown_from_recorded_peak_blocks_buys(env) -> None:
    cfg, ledger, notifier = env
    ledger.append({"status": "no_trade", "account": {"equity": 200_000.0}})
    broker = SimBroker(now=MONDAY_PREOPEN)  # 100k now = -50% from the 200k peak
    rec = run_once(cfg, broker, ledger, notifier, bars_loader=loader(uptrend()))
    assert rec["status"] == "no_trade" and "drawdown" in rec["message"]


def test_open_orders_and_blocked_account_stop_the_run(env) -> None:
    cfg, ledger, notifier = env
    broker = SimBroker(now=MONDAY_PREOPEN, pending=[{"symbol": "SPY", "side": "buy"}])
    assert run_once(cfg, broker, ledger, notifier, bars_loader=loader(uptrend()))["status"] == (
        "blocked"
    )
    blocked = SimBroker(now=MONDAY_PREOPEN, trading_blocked=True)
    assert run_once(cfg, blocked, ledger, notifier, bars_loader=loader(uptrend()))["status"] == (
        "halted"
    )
    assert broker.submitted == [] and blocked.submitted == []


def test_capital_setting_caps_the_order(env, tmp_path) -> None:
    cfg = AgentConfig(capital=10_000, state_dir=str(tmp_path / "s2"))
    broker = SimBroker(now=MONDAY_PREOPEN)
    rec = run_once(
        cfg, broker, Ledger(cfg.state_path), Notifier(None), bars_loader=loader(uptrend())
    )
    assert broker.submitted[0].qty * rec["decision"]["close"] <= 10_000


def test_loader_failure_is_recorded(env) -> None:
    cfg, ledger, notifier = env

    def boom(symbol, n):
        raise RuntimeError("network down")

    rec = run_once(cfg, SimBroker(now=MONDAY_PREOPEN), ledger, notifier, bars_loader=boom)
    assert rec["status"] == "error" and "network down" in rec["message"]
    assert json.loads(ledger.path.read_text().splitlines()[-1])["traceback"]


# --- configuration, credentials and safety guards --------------------------------------------


def test_env_file_and_credentials(tmp_path) -> None:
    f = tmp_path / ".env"
    f.write_text('# c\nALPACA_API_KEY="PKabc"\nALPACA_SECRET_KEY=s3cret\nALPACA_PAPER=true\n')
    creds = load_credentials(read_env_file(f))
    assert creds.paper and creds.api_key == "PKabc"
    assert "s3cret" not in repr(creds) and "PKabc" not in repr(creds)
    assert not load_credentials(
        {"ALPACA_API_KEY": "k", "ALPACA_SECRET_KEY": "s", "ALPACA_PAPER": "false"}
    ).paper
    with pytest.raises(RuntimeError, match="not set"):
        load_credentials({})


def test_live_trading_needs_three_switches(monkeypatch) -> None:
    paper = {"ALPACA_API_KEY": "k", "ALPACA_SECRET_KEY": "s", "ALPACA_PAPER": "true"}
    live = {**paper, "ALPACA_PAPER": "false"}
    cfg = AgentConfig()
    with pytest.raises(ValueError, match="ALPACA_PAPER is not false"):
        commands.make_broker(cfg, paper, live=True, sim=False)
    with pytest.raises(ValueError, match="--live was not given"):
        commands.make_broker(cfg, live, live=False, sim=False)
    with pytest.raises(ValueError, match="allow_live"):
        commands.make_broker(cfg, live, live=True, sim=False)

    built: list[Credentials] = []
    monkeypatch.setattr(commands, "AlpacaBroker", lambda c: built.append(c) or "broker")
    commands.make_broker(AgentConfig(allow_live=True), live, live=True, sim=False)
    commands.make_broker(cfg, paper, live=False, sim=False)
    assert [c.paper for c in built] == [False, True]


def test_agent_config_validation() -> None:
    assert AgentConfig.from_config({"trading": {"symbol": "QQQ"}}).symbol == "QQQ"
    with pytest.raises(ValueError, match="unknown agent settings"):
        AgentConfig.from_config({"agent": {"max_lossss": 1}})
    with pytest.raises(ValueError):
        AgentConfig(capital=-5)
    with pytest.raises(ValueError):
        AgentConfig(strategy="yolo")


def test_notifier_failure_never_raises() -> None:
    assert Notifier(None).send("hello") is False
    assert Notifier("http://127.0.0.1:9/nothing", timeout=2).send("hello") is False


# --- command line ---------------------------------------------------------------------------


def test_cli_sim_dry_run_and_kill_switch(project_root, monkeypatch, capsys) -> None:
    now = pd.Timestamp.now(tz="UTC")
    clock = SimBroker(now=now).clock()
    session = session_date(clock.now, clock.is_open, clock.next_open)
    last = SimBroker(now=now).previous_trading_day(session)
    monkeypatch.setattr("trading_lab.agent.runner.default_bars_loader", loader(uptrend(str(last))))
    assert main(["agent", "run", "--sim", "--dry-run"]) == 0
    assert "DRY_RUN" in capsys.readouterr().out
    assert main(["agent", "kill", "--reason", "test"]) == 0
    assert (project_root / "state" / "KILL").exists()
    assert main(["agent", "run", "--sim", "--dry-run"]) == 0
    assert "HALTED" in capsys.readouterr().out
    assert main(["agent", "resume"]) == 0
    assert not (project_root / "state" / "KILL").exists()


def test_plan_reports_already_at_target() -> None:
    p = plan_trade(0.0, 100.0, 100_000, 0, 100_000, band=0.05, allow_buys=True)
    assert p["side"] is None and p["reason"] == "already at target"


# --- Telegram notifications -----------------------------------------------------------------


class _FakeResponse:
    def __init__(self, body: dict) -> None:
        self.body = json.dumps(body).encode()

    def read(self) -> bytes:
        return self.body

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> None:
        return None


def test_telegram_message_is_sent_to_the_chat(monkeypatch) -> None:
    sent = []

    def fake_urlopen(req, timeout):
        sent.append((req.full_url, dict(urllib.parse.parse_qsl(req.data.decode()))))
        return _FakeResponse({"ok": True, "result": {}})

    monkeypatch.setattr("urllib.request.urlopen", fake_urlopen)
    n = Notifier.from_env({"TELEGRAM_BOT_TOKEN": "123:abc", "TELEGRAM_CHAT_ID": "42"})
    assert n.channels == ["telegram"]
    assert n.send("x" * 5000) is True
    ((url, params),) = sent
    assert url.endswith("/bot123:abc/sendMessage")
    assert params["chat_id"] == "42" and len(params["text"]) == 4096


def test_telegram_failure_hides_the_token(monkeypatch, capsys) -> None:
    def failing(req, timeout):
        raise OSError(f"cannot open {req.full_url}")

    monkeypatch.setattr("urllib.request.urlopen", failing)
    n = Notifier("", "999:SECRET", "42")
    assert n.send("hello") is False
    err = capsys.readouterr().err
    assert "telegram notification failed" in err and "SECRET" not in err


def test_notify_test_finds_chat_id_and_reports_missing_config(
    project_root, monkeypatch, capsys
) -> None:
    assert main(["agent", "notify-test"]) == 1
    assert "No notification channel" in capsys.readouterr().out

    (project_root / ".env").write_text("TELEGRAM_BOT_TOKEN=1:t\n")
    updates = [{"message": {"chat": {"id": 777, "username": "me", "type": "private"}}}]
    monkeypatch.setattr(Notifier, "telegram_call", lambda self, method, params=None: updates)
    assert main(["agent", "notify-test"]) == 0
    assert "777" in capsys.readouterr().out
