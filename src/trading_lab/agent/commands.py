"""
``trading-lab agent ...`` commands.

    trading-lab agent run [--dry-run] [--force] [--live] [--sim]
    trading-lab agent status
    trading-lab agent kill [--reason TEXT]
    trading-lab agent resume
"""

from __future__ import annotations

import argparse
from typing import Any

import pandas as pd

from ..config import load_config
from .broker import AlpacaBroker, Broker, SimBroker
from .config import AgentConfig, load_credentials, load_env
from .ledger import Ledger
from .notify import Notifier
from .runner import run_once


def make_broker(cfg: AgentConfig, env: dict[str, str], live: bool, sim: bool) -> Broker:
    """
    Build the broker, refusing live trading unless it is enabled in three places.

    Live needs ``ALPACA_PAPER=false`` in .env, ``agent.allow_live: true`` in the config
    and ``--live`` on the command line. Any mismatch is an error, never a silent fallback.
    """
    if sim:
        if live:
            raise ValueError("--sim and --live cannot be combined")
        return SimBroker(now=pd.Timestamp.now(tz="UTC"))
    creds = load_credentials(env)
    if creds.paper and live:
        raise ValueError("--live given but ALPACA_PAPER is not false: refusing to guess")
    if not creds.paper:
        if not live:
            raise ValueError("ALPACA_PAPER=false (live keys) but --live was not given")
        if not cfg.allow_live:
            raise ValueError("live trading is disabled: set agent.allow_live: true in the config")
    return AlpacaBroker(creds)


def _setup(args: argparse.Namespace) -> tuple[AgentConfig, dict[str, str], Ledger]:
    cfg = AgentConfig.from_config(load_config(args.config))
    return cfg, load_env(), Ledger(cfg.state_path)


def cmd_agent_run(args: argparse.Namespace) -> int:
    cfg, env, ledger = _setup(args)
    broker = make_broker(cfg, env, live=args.live, sim=args.sim)
    notifier = Notifier(env.get("NOTIFY_WEBHOOK_URL"))
    rec = run_once(cfg, broker, ledger, notifier, dry_run=args.dry_run, force=args.force)
    return 1 if rec["status"] == "error" else 0


def cmd_agent_status(args: argparse.Namespace) -> int:
    cfg, env, ledger = _setup(args)
    print(f"State: {ledger.state_dir}")
    print(f"Kill switch: {'ON' if ledger.killed() else 'off'}")
    broker = make_broker(cfg, env, live=args.live, sim=False)
    a = broker.account()
    c = broker.clock()
    mode = "paper" if broker.paper else "LIVE"
    print(
        f"Account ({mode}): status {a.status}, equity ${a.equity:,.2f}, cash ${a.cash:,.2f}, "
        f"previous close ${a.last_equity:,.2f}"
    )
    print(f"Market: {'open' if c.is_open else 'closed'}; next open {c.next_open}")
    print(f"{cfg.symbol} position: {broker.position_qty(cfg.symbol):g} shares")
    orders = broker.open_orders(cfg.symbol)
    print(f"Open orders: {orders if orders else 'none'}")
    recent: list[dict[str, Any]] = ledger.records()[-5:]
    print("Last runs:" if recent else "Last runs: none")
    for r in recent:
        tag = " (dry run)" if r.get("dry_run") else ""
        print(
            f"  {r.get('started_at', '')[:19]} {r.get('session', '?')} {r['status']}{tag}: "
            f"{r.get('message', '')}"
        )
    return 0


def cmd_agent_kill(args: argparse.Namespace) -> int:
    _, _, ledger = _setup(args)
    ledger.kill(args.reason)
    print(f"Kill switch ON ({args.reason}). The agent will not trade until `agent resume`.")
    print("Existing positions and open orders are NOT changed: manage them in Alpaca if needed.")
    return 0


def cmd_agent_resume(args: argparse.Namespace) -> int:
    _, _, ledger = _setup(args)
    print("Kill switch removed." if ledger.resume() else "Kill switch was not on.")
    return 0


def add_agent_parser(sub: Any) -> None:
    agent = sub.add_parser("agent", help="paper/live trading agent (Alpaca)")
    asub = agent.add_subparsers(dest="agent_command", required=True)

    p = asub.add_parser("run", help="run once: decide, check limits, place at most one order")
    p.add_argument("--dry-run", action="store_true", help="decide and report, place no order")
    p.add_argument("--force", action="store_true", help="run even if this session was handled")
    p.add_argument("--live", action="store_true", help="required for live (non-paper) keys")
    p.add_argument("--sim", action="store_true", help="use the in-memory simulator, no keys")
    p.set_defaults(func=cmd_agent_run)

    p = asub.add_parser("status", help="account, position, open orders and recent runs")
    p.add_argument("--live", action="store_true", help="required for live (non-paper) keys")
    p.set_defaults(func=cmd_agent_status)

    p = asub.add_parser("kill", help="stop the agent from trading until resumed")
    p.add_argument("--reason", default="manual", help="recorded in state/KILL")
    p.set_defaults(func=cmd_agent_kill)

    p = asub.add_parser("resume", help="remove the kill switch")
    p.set_defaults(func=cmd_agent_resume)
