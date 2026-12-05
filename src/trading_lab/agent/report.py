"""
Paper-trading report: is the agent doing what the backtest says it should?

Compares, over the same dates:

- the account's actual return (Alpaca portfolio history),
- the return the backtest of the same rule expects (next-open fills, same costs),
- buying and holding SPY,

and checks the plumbing: runs by status, missed sessions, errors, fill prices against the
day's open (the backtest assumes the open), and the gap between target and actual position.
"""

from __future__ import annotations

import datetime as dt
from typing import Any

import pandas as pd

from ..backtest import max_drawdown, strategy_returns
from .broker import MARKET_TZ, Broker
from .config import AgentConfig
from .ledger import Ledger
from .strategy import banded, rule_weights

BACKTEST_COST = 0.0011  # per unit of position change, as in the studies


def _bar_dates(bars: pd.DataFrame) -> pd.DatetimeIndex:
    return pd.DatetimeIndex(
        pd.DatetimeIndex(bars["time"]).tz_convert(MARKET_TZ).tz_localize(None).normalize()
    )


def expected_returns(bars: pd.DataFrame, cfg: AgentConfig, start: dt.date) -> pd.Series:
    """Daily returns the backtest of the agent's rule gives from ``start`` (next-open fills)."""
    close = pd.Series(bars["close"].to_numpy(float), index=_bar_dates(bars))
    open_ = pd.Series(bars["open"].to_numpy(float), index=close.index)
    w = banded(rule_weights(close, cfg), cfg.rebalance_band)
    r = strategy_returns(close, w, BACKTEST_COST, open_, "next_open")["return"]
    return r[r.index >= pd.Timestamp(start)]


def fill_slippage(orders: list[dict[str, Any]], bars: pd.DataFrame) -> list[dict[str, Any]]:
    """Fill price vs that day's open; positive = worse than the backtest assumed."""
    opens = pd.Series(bars["open"].to_numpy(float), index=_bar_dates(bars))
    out = []
    for o in orders:
        if not o.get("filled_avg_price") or not o.get("filled_at"):
            continue
        day = pd.Timestamp(o["filled_at"]).tz_convert(MARKET_TZ).tz_localize(None).normalize()
        if day not in opens.index:
            continue
        sign = 1.0 if o["side"] == "buy" else -1.0
        slip = sign * (float(o["filled_avg_price"]) / opens[day] - 1)
        out.append({**o, "date": str(day.date()), "open": float(opens[day]), "slippage": slip})
    return out


def missed_sessions(records: list[dict[str, Any]], trading_days: pd.DatetimeIndex) -> list[str]:
    """Trading days with no completed (non-dry-run) run for that session."""
    handled = {
        r.get("session")
        for r in records
        if not r.get("dry_run") and r.get("status") in {"submitted", "no_trade", "skipped"}
    }
    return [str(d.date()) for d in trading_days if str(d.date()) not in handled]


def build_report(
    cfg: AgentConfig,
    broker: Broker,
    ledger: Ledger,
    bars: pd.DataFrame,
    start: dt.date | None = None,
) -> dict[str, Any]:
    records = [r for r in ledger.records() if not r.get("dry_run")]
    sessions = sorted(r["session"] for r in records if r.get("session"))
    if start is None:
        if not sessions:
            raise ValueError("no paper runs in the ledger yet: nothing to report")
        start = dt.date.fromisoformat(sessions[0])
    days = _bar_dates(bars)
    period_days = days[days >= pd.Timestamp(start)]

    rep: dict[str, Any] = {
        "start": str(start),
        "symbol": cfg.symbol,
        "trading_days": len(period_days),
    }

    equity = broker.equity_history(start)
    equity = equity[equity > 0]
    if len(equity) >= 2:
        rep["actual"] = {
            "return": float(equity.iloc[-1] / equity.iloc[0] - 1),
            "max_drawdown": max_drawdown(equity / equity.iloc[0]),
            "equity": float(equity.iloc[-1]),
        }
    exp = expected_returns(bars, cfg, start)
    if len(exp):
        eq = (1 + exp).cumprod()
        rep["expected"] = {"return": float(eq.iloc[-1] - 1), "max_drawdown": max_drawdown(eq)}
    close = pd.Series(bars["close"].to_numpy(float), index=days)
    before = close[close.index < pd.Timestamp(start)]
    if len(before) and len(period_days):
        rep["spy_hold"] = {"return": float(close.iloc[-1] / before.iloc[-1] - 1)}
    if "actual" in rep and "expected" in rep:
        rep["tracking_gap"] = rep["actual"]["return"] - rep["expected"]["return"]

    statuses: dict[str, int] = {}
    for r in records:
        statuses[r["status"]] = statuses.get(r["status"], 0) + 1
    rep["runs"] = statuses
    rep["errors"] = [
        {"session": r.get("session"), "message": r.get("message")}
        for r in records
        if r["status"] in {"error", "halted", "blocked"}
    ][-5:]
    rep["missed_sessions"] = missed_sessions(records, period_days)

    orders = broker.closed_orders(cfg.symbol, start)
    fills = fill_slippage(orders, bars)
    rep["orders"] = {
        "closed": len(orders),
        "filled": len(fills),
        "not_filled": [o for o in orders if not o.get("filled_avg_price")],
        "avg_slippage": float(sum(f["slippage"] for f in fills) / len(fills)) if fills else None,
        "fills": fills[-10:],
    }

    last = next((r for r in reversed(records) if r.get("decision")), None)
    acct = broker.account()
    qty = broker.position_qty(cfg.symbol)
    actual_w = qty * float(close.iloc[-1]) / acct.equity if acct.equity > 0 else 0.0
    rep["position"] = {
        "shares": qty,
        "actual_weight": actual_w,
        "target_weight": last["decision"]["target_weight"] if last else None,
    }
    return rep


def format_report(rep: dict[str, Any]) -> str:
    def pct(x: float | None) -> str:
        return "n/a" if x is None else f"{x:+.2%}"

    lines = [
        f"Agent report {rep['symbol']} since {rep['start']} ({rep['trading_days']} trading days)"
    ]
    a, e, s = rep.get("actual", {}), rep.get("expected", {}), rep.get("spy_hold", {})
    lines.append(
        f"Return: actual {pct(a.get('return'))}, backtest expects {pct(e.get('return'))}, "
        f"holding {rep['symbol']} {pct(s.get('return'))}"
    )
    if "tracking_gap" in rep:
        lines.append(f"Tracking gap (actual - expected): {pct(rep['tracking_gap'])}")
    if a:
        lines.append(f"Equity ${a['equity']:,.2f}; max drawdown {a['max_drawdown']:.1%}")
    p = rep["position"]
    tgt = "n/a" if p["target_weight"] is None else f"{p['target_weight']:.0%}"
    lines.append(f"Position: {p['shares']:g} shares = {p['actual_weight']:.0%} (target {tgt})")
    runs = ", ".join(f"{k} {v}" for k, v in sorted(rep["runs"].items())) or "none"
    lines.append(f"Runs: {runs}")
    missed = rep["missed_sessions"]
    lines.append(
        f"Missed sessions: {len(missed)}" + (f" ({', '.join(missed[-5:])})" if missed else "")
    )
    o = rep["orders"]
    slip = "n/a" if o["avg_slippage"] is None else f"{o['avg_slippage']:+.3%}"
    lines.append(f"Orders: {o['closed']} closed, {o['filled']} filled; average fill vs open {slip}")
    for err in rep["errors"]:
        lines.append(f"Problem {err['session']}: {err['message']}")
    return "\n".join(lines)
