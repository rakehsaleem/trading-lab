"""
Runner for the intraday study. Protocol and status: experiments/intraday/PLAN.md.

    python experiments/intraday/run.py --list
    python experiments/intraday/run.py --all          # resumable
    python experiments/intraday/run.py --only I1 --force
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
import traceback
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trading_lab.backtest import performance
from trading_lab.research import harness as H
from trading_lab.research import intraday as ID

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
DAILY = RESULTS / "daily"
COST = 0.0002
SUB_PERIODS = {"2016-2020": ("2016-01-01", "2020-12-31"), "2021-2026": ("2021-01-01", "2026-12-31")}


class Context:
    def __init__(self) -> None:
        self.days, self.minutes = ID.load()
        self.days = self.days.iloc[1:]  # the first session has no previous close
        self.hashes = ID.file_hashes()

    def returns(self, sid: str, cost: float = COST) -> pd.Series:
        d, m = self.days, self.minutes
        if sid == "BH":
            return ID.buy_and_hold(d)
        if sid == "I1":
            return ID.overnight(d, cost)
        if sid == "I2":
            return ID.intraday_hold(d, cost)
        if sid == "I3":
            return ID.intraday_momentum(d, m, cost)
        if sid == "I4":
            return ID.opening_range_breakout(d, m, cost)
        if sid == "I5":
            return ID.gap_down_fade(d, cost)
        if sid == "I6":
            return (1 + ID.overnight(d, cost)) * (1 + ID.intraday_momentum(d, m, cost)) - 1
        raise KeyError(sid)


def metrics(r: pd.Series) -> dict[str, float]:
    m = performance(r)
    m["volatility"] = float(r.std() * np.sqrt(252))
    return m


def evaluate(ctx: Context, sid: str, cost: float = COST) -> dict[str, Any]:
    r, bh = ctx.returns(sid, cost), ctx.returns("BH")
    gross = ctx.returns(sid, 0.0)
    traded = gross != 0
    legs = 2 if sid in ("I1", "I2", "I3", "I4", "I5") else 4
    per_trade = float(gross[traded].mean()) if traded.any() else 0.0
    diff = H.bootstrap_sharpe_diff(r, bh)
    m, mb = metrics(r), metrics(bh)
    beats = diff["lo"] > 0 and m["cagr"] > mb["cagr"]
    out: dict[str, Any] = {
        "metrics": m,
        "buy_and_hold": mb,
        "vs_BH": diff | {"cagr_diff": m["cagr"] - mb["cagr"]},
        "verdict": "beats market"
        if beats
        else ("risk-adjusted edge only" if diff["lo"] > 0 else "no edge"),
        "share_sessions_traded": float(traded.mean()),
        "avg_gross_return_per_session_traded_bp": per_trade * 1e4,
        "break_even_cost_per_side_bp": per_trade / legs * 1e4 if sid != "I6" else None,
        "sub_periods": {},
    }
    for name, (a, b) in SUB_PERIODS.items():
        rs, bs = r.loc[a:b], bh.loc[a:b]
        out["sub_periods"][name] = {
            "sharpe": metrics(rs)["sharpe"],
            "cagr": metrics(rs)["cagr"],
            "bh_sharpe": metrics(bs)["sharpe"],
            "bh_cagr": metrics(bs)["cagr"],
        }
    yearly = (1 + r).groupby(r.index.year).prod() - 1
    out["yearly_returns"] = {int(k): float(v) for k, v in yearly.items()}
    return out


def make(sid: str) -> Callable[[Context], dict[str, Any]]:
    def run(ctx: Context) -> dict[str, Any]:
        out = evaluate(ctx, sid)
        out["daily"] = {sid: ctx.returns(sid), "BH": ctx.returns("BH")}
        return out

    return run


def exp_robustness(ctx: Context) -> dict[str, Any]:
    out = {}
    for sid in ("I1", "I2", "I3", "I4", "I5", "I6"):
        base = json.loads((RESULTS / f"{sid}.json").read_text())
        x2 = evaluate(ctx, sid, 2 * COST)
        checks = {
            "cost_x2": {"sharpe_diff": x2["vs_BH"]["point"], "cagr_diff": x2["vs_BH"]["cagr_diff"]},
            **{
                f"period_{k}": {
                    "sharpe_diff": v["sharpe"] - v["bh_sharpe"],
                    "cagr_diff": v["cagr"] - v["bh_cagr"],
                }
                for k, v in base["sub_periods"].items()
            },
        }
        passed = base["verdict"] == "beats market"
        robust = passed and all(
            c["sharpe_diff"] > 0 and c["cagr_diff"] > 0 for c in checks.values()
        )
        out[sid] = {"passed_verdict_1": passed, "checks": checks, "robust": robust}
    return out


EXPERIMENTS: dict[str, tuple[str, Callable[[Context], dict[str, Any]]]] = {
    "I1": ("Overnight: buy close, sell next open", make("I1")),
    "I2": ("Daytime: buy open, sell close", make("I2")),
    "I3": ("Intraday momentum: last 30 min if first 30 min up", make("I3")),
    "I4": ("Opening-range (30 min) breakout, exit at close", make("I4")),
    "I5": ("Gap-down (< -0.5%) fade, open to close", make("I5")),
    "I6": ("Overnight + intraday momentum", make("I6")),
    "C": ("Robustness: doubled costs, sub-periods", exp_robustness),
}


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def log(line: str) -> None:
    with open(HERE / "LOG.md", "a", encoding="utf-8") as f:
        f.write(f"- {datetime.now():%Y-%m-%d %H:%M} {line}\n")
    print(line)


def to_jsonable(x: Any) -> Any:
    if isinstance(x, dict):
        return {str(k): to_jsonable(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [to_jsonable(v) for v in x]
    if isinstance(x, np.integer | np.floating):
        return x.item()
    return x


def save(eid: str, desc: str, out: dict[str, Any], ctx: Context, seconds: float) -> None:
    DAILY.mkdir(parents=True, exist_ok=True)
    daily = out.pop("daily", None)
    if daily:
        pd.DataFrame(daily).to_csv(DAILY / f"{eid}.csv.gz", compression="gzip")
    record = {
        "id": eid,
        "description": desc,
        "finished": datetime.now().isoformat(timespec="seconds"),
        "seconds": round(seconds, 1),
        "git_commit": git_commit(),
        "data_hashes": ctx.hashes,
        "cost_per_side": COST,
        **out,
    }
    (RESULTS / f"{eid}.json").write_text(json.dumps(to_jsonable(record), indent=2))


def leaderboard() -> None:
    rows = []
    for sid in ("I1", "I2", "I3", "I4", "I5", "I6"):
        f = RESULTS / f"{sid}.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        m, d, b = r["metrics"], r["vs_BH"], r["buy_and_hold"]
        if not rows:
            rows.append(
                f"| BH | Buy and hold SPY | {b['sharpe']:.2f} | {b['cagr']:.1%} | "
                f"{b['max_drawdown']:.0%} | 100% | | | |"
            )
        be = r["break_even_cost_per_side_bp"]
        rows.append(
            f"| {sid} | {r['description']} | {m['sharpe']:.2f} | {m['cagr']:.1%} | "
            f"{m['max_drawdown']:.0%} | {r['share_sessions_traded']:.0%} | "
            f"{d['point']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}] | "
            f"{'' if be is None else f'{be:.1f}'} | {r['verdict']} |"
        )
    text = [
        "# Intraday leaderboard",
        "",
        "SPY, 2016-01-05 to 2026-12-04, 0.02% cost per side. Generated by `run.py`; protocol in "
        "[PLAN.md](PLAN.md).",
        "",
        "| ID | Strategy | Sharpe | CAGR | Max DD | Sessions traded | ΔSharpe vs BH [90%] | "
        "Break-even cost/side (bp) | Verdict |",
        "|---|---|---|---|---|---|---|---|---|",
        *rows,
    ]
    (HERE / "LEADERBOARD.md").write_text("\n".join(text) + "\n", encoding="utf-8")


def summary(eid: str, out: dict[str, Any]) -> str:
    if eid == "C":
        return "C: robust = " + ", ".join(f"{k}:{v['robust']}" for k, v in out.items())
    m, d = out["metrics"], out["vs_BH"]
    return (
        f"{eid}: Sharpe {m['sharpe']:.2f}, CAGR {m['cagr']:.1%} (BH "
        f"{out['buy_and_hold']['cagr']:.1%}); vs BH {d['point']:+.2f} [{d['lo']:+.2f}, "
        f"{d['hi']:+.2f}] -> {out['verdict']}"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--only")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args(argv)
    if args.list:
        for eid, (desc, _) in EXPERIMENTS.items():
            done = "done" if (RESULTS / f"{eid}.json").exists() else "todo"
            print(f"{eid:4s} {done:5s} {desc}")
        return 0
    ids = [i for i in (list(EXPERIMENTS) if args.all else (args.only or "").split(",")) if i]
    if not ids or any(i not in EXPERIMENTS for i in ids):
        print(f"unknown or no experiments: {ids}", file=sys.stderr)
        return 2
    todo = [i for i in ids if args.force or not (RESULTS / f"{i}.json").exists()]
    if not todo:
        leaderboard()
        print("nothing to do")
        return 0
    RESULTS.mkdir(parents=True, exist_ok=True)
    ctx = Context()
    failures = 0
    for eid in todo:
        desc, fn = EXPERIMENTS[eid]
        t0 = time.time()
        try:
            out = fn(ctx)
        except Exception:  # noqa: BLE001
            failures += 1
            log(f"{eid}: FAILED\n```\n{traceback.format_exc()}```")
            continue
        line = summary(eid, out)
        save(eid, desc, out, ctx, time.time() - t0)
        leaderboard()
        log(line)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
