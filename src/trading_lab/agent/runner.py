"""
One agent run: read the account, decide, check limits, place at most one order, record it.

Designed to be run once per trading day, before the open (e.g. 08:30-09:20 New York
time), so the order executes in the opening auction. That matches the backtest's
``next_open`` execution: signal at the close of day t, fill at the open of day t+1.

Every run appends one record to the ledger, whatever happens, and running twice
for the same session does nothing the second time (unless forced).
"""

from __future__ import annotations

import datetime as dt
import math
import traceback
import uuid
from collections.abc import Callable
from typing import Any

import pandas as pd

from ..ingestion import drop_incomplete_bar
from .broker import MARKET_TZ, Broker
from .config import AgentConfig
from .ledger import Ledger
from .notify import Notifier
from .strategy import decide

BarsLoader = Callable[[str, int], pd.DataFrame]
CASH_BUFFER = 0.02  # keep 2% spare cash on buys: the open can gap above the last close


def default_bars_loader(symbol: str, num_bars: int) -> pd.DataFrame:
    from ..ingestion import fetch_daily_bars

    return fetch_daily_bars(symbol, num_bars=num_bars)


def session_date(now: pd.Timestamp, is_open: bool, next_open: pd.Timestamp) -> dt.date:
    """The trading session an order placed now would execute in."""
    if is_open:
        return now.tz_convert(MARKET_TZ).date()
    return next_open.tz_convert(MARKET_TZ).date()


def choose_time_in_force(now: pd.Timestamp, is_open: bool) -> str:
    """
    ``opg`` (opening auction, as in the backtest) when Alpaca accepts it, else ``day``.

    Alpaca rejects ``opg`` orders between 09:28 and 19:00 New York time. In that window a
    ``day`` market order is used: it fills immediately if the market is open, or is queued
    for the next open if it is closed.
    """
    if is_open:
        return "day"
    t = now.tz_convert(MARKET_TZ).time()
    return "day" if dt.time(9, 28) <= t < dt.time(19, 0) else "opg"


def plan_trade(
    target_weight: float,
    price: float,
    capital: float,
    current_qty: float,
    cash: float,
    band: float,
    allow_buys: bool,
) -> dict[str, Any]:
    """
    Whole-share order that moves the position toward ``target_weight`` of ``capital``.

    Returns a dict with ``target_qty``, ``side`` (``buy``/``sell``/None), ``qty`` and ``reason``.
    """
    target_qty = math.floor(target_weight * capital / price)
    delta = target_qty - current_qty
    plan: dict[str, Any] = {"target_qty": target_qty, "side": None, "qty": 0, "reason": ""}
    full_exit = target_qty == 0 and current_qty > 0
    if delta == 0:
        plan["reason"] = "already at target"
        return plan
    if abs(delta) * price < band * capital and not full_exit:
        plan["reason"] = (
            f"change of {delta:+.0f} shares (${abs(delta) * price:,.0f}) is inside the "
            f"{band:.0%} rebalance band"
        )
        return plan
    if delta > 0:
        if not allow_buys:
            plan["reason"] = "buy blocked by a risk limit"
            return plan
        affordable = math.floor(cash / (price * (1 + CASH_BUFFER)))
        qty = min(math.floor(delta), max(affordable, 0))
        if qty <= 0:
            plan["reason"] = "not enough cash for one share"
            return plan
        plan.update(side="buy", qty=qty)
        if qty < delta:
            plan["reason"] = f"buy reduced from {delta:.0f} to {qty} shares by available cash"
    elif delta < 0:
        qty = min(math.floor(-delta), math.floor(current_qty))  # long-only: never sell short
        if qty <= 0:
            plan["reason"] = "nothing to sell"
            return plan
        plan.update(side="sell", qty=qty)
    return plan


def run_once(
    cfg: AgentConfig,
    broker: Broker,
    ledger: Ledger,
    notifier: Notifier,
    bars_loader: BarsLoader | None = None,
    dry_run: bool = False,
    force: bool = False,
) -> dict[str, Any]:
    """Run the agent once and return the ledger record it wrote."""
    rec: dict[str, Any] = {
        "run_id": uuid.uuid4().hex[:12],
        "started_at": pd.Timestamp.now(tz="UTC").isoformat(),
        "symbol": cfg.symbol,
        "broker": broker.name,
        "paper": broker.paper,
        "dry_run": dry_run,
        "forced": force,
        "config": cfg.to_dict(),
    }
    mode = "PAPER" if broker.paper else "LIVE"
    mode += " DRY-RUN" if dry_run else ""

    def finish(status: str, message: str, notify: bool = True) -> dict[str, Any]:
        rec["status"], rec["message"] = status, message
        rec["finished_at"] = pd.Timestamp.now(tz="UTC").isoformat()
        ledger.append(rec)
        text = f"[{mode}] {cfg.symbol} {rec.get('session', '')}: {status.upper()}: {message}"
        if notify:
            notifier.send(text)
        else:
            print(text)
        return rec

    try:
        if ledger.killed():
            reason = ledger.kill_file.read_text(encoding="utf-8").strip()
            return finish("halted", f"kill switch is on ({reason}); run `trading-lab agent resume`")

        clock = broker.clock()
        session = session_date(clock.now, clock.is_open, clock.next_open)
        rec["session"] = str(session)
        rec["clock"] = {"now": clock.now.isoformat(), "is_open": clock.is_open}

        if not dry_run and not force and (prev := ledger.handled(str(session), cfg.symbol)):
            return finish(
                "skipped",
                f"session already handled by run {prev['run_id']} ({prev['status']})",
                notify=False,
            )

        account = broker.account()
        rec["account"] = {
            "equity": account.equity,
            "last_equity": account.last_equity,
            "cash": account.cash,
            "status": account.status,
        }
        if account.status.upper() != "ACTIVE" or account.trading_blocked:
            return finish("halted", f"account not tradable (status {account.status})")

        load = bars_loader or default_bars_loader
        bars = drop_incomplete_bar(load(cfg.symbol, cfg.bars_history), now=clock.now)
        expected = broker.previous_trading_day(session)
        decision = decide(bars, cfg)
        rec["decision"] = decision.to_dict()
        if decision.bar_date != str(expected):
            return finish(
                "error",
                f"stale data: last completed bar is {decision.bar_date}, expected {expected}",
            )

        pending = broker.open_orders(cfg.symbol)
        if pending and not force:
            rec["open_orders"] = pending
            return finish("blocked", f"{len(pending)} open order(s) for {cfg.symbol} already")

        # Risk limits: breaching one blocks adding to the position, never reducing it.
        daily = account.equity / account.last_equity - 1 if account.last_equity > 0 else 0.0
        peak = max(ledger.peak_equity() or 0.0, account.equity)
        drawdown = account.equity / peak - 1
        breaches = []
        if daily <= -cfg.max_daily_loss:
            breaches.append(f"daily loss {daily:.1%} beyond -{cfg.max_daily_loss:.0%}")
        if drawdown <= -cfg.max_drawdown:
            breaches.append(f"drawdown {drawdown:.1%} beyond -{cfg.max_drawdown:.0%}")
        rec["risk"] = {
            "daily_change": daily,
            "peak_equity": peak,
            "drawdown": drawdown,
            "breaches": breaches,
        }

        capital = min(cfg.capital or account.equity, account.equity)
        current = broker.position_qty(cfg.symbol)
        plan = plan_trade(
            decision.target_weight,
            decision.close,
            capital,
            current,
            account.cash,
            cfg.rebalance_band,
            allow_buys=not breaches,
        )
        tif = choose_time_in_force(clock.now, clock.is_open)
        rec["plan"] = {**plan, "current_qty": current, "capital": capital, "time_in_force": tif}

        summary = (
            f"trend {'ON' if decision.trend_on else 'OFF'} (close {decision.close:.2f} vs "
            f"{cfg.trend_window}-day avg {decision.sma:.2f}), vol {decision.vol_forecast:.1%} -> "
            f"target {decision.target_weight:.0%} of ${capital:,.0f} = {plan['target_qty']} sh; "
            f"holding {current:g}"
        )
        if breaches:
            summary += f"; RISK: {'; '.join(breaches)}"
        if plan["side"] is None:
            return finish("no_trade", f"{summary}. No order: {plan['reason']}.")

        order_text = f"{plan['side'].upper()} {plan['qty']} ({tif})"
        if dry_run:
            return finish("dry_run", f"{summary}. Would place {order_text}.")

        client_id = f"tl-{session}-{cfg.symbol}-{plan['side']}"
        if force:
            client_id += f"-{rec['run_id']}"
        order = broker.submit_market_order(cfg.symbol, plan["qty"], plan["side"], tif, client_id)
        rec["order"] = order.__dict__
        return finish("submitted", f"{summary}. Placed {order_text}, status {order.status}.")
    except Exception as exc:  # noqa: BLE001 - every failure must be recorded and reported
        rec["traceback"] = traceback.format_exc()
        return finish("error", f"{type(exc).__name__}: {exc}")
