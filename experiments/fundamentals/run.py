"""
Runner for the fundamentals study. Protocol and status: experiments/fundamentals/PLAN.md.

    python experiments/fundamentals/run.py --download   # SEC data (needs SEC_USER_AGENT)
    python experiments/fundamentals/run.py --list
    python experiments/fundamentals/run.py --all        # resumable
    python experiments/fundamentals/run.py --only F1 --force

Reuses the stock-selection study's universe, portfolio engine and evaluation
(experiments/stocks/run.py), with this study's test period.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import sys
import time
import traceback
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from trading_lab.research import fundamentals as FD
from trading_lab.research import harness as H
from trading_lab.research import portfolio as P

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
DAILY = RESULTS / "daily"
FACTOR_FILE = FD.fundamentals_dir() / "factors.csv.gz"

_spec = importlib.util.spec_from_file_location("stock_run", HERE.parent / "stocks" / "run.py")
S = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(S)
# This study's period (PLAN.md): the stock runner reads these module settings at call time.
S.FIRST_SIGNAL = pd.Timestamp("2011-12-30")
S.START = pd.Timestamp("2012-01-03")
S.SUB_PERIODS = {
    "2012-2018": ("2012-01-01", "2018-12-31"),
    "2019-2026": ("2019-01-01", "2026-12-31"),
}
EAR_MAX_AGE = 63
FUND_COLS = ["gpa", "roa", "accruals", "asset_growth"]


# --- factors --------------------------------------------------------------------------------


def _read(path: Path) -> Any | None:
    if not path.exists():
        return None
    text = path.read_text(encoding="utf-8")
    return None if text == "404" else json.loads(text)


def build_factors(ctx: Any) -> pd.DataFrame:
    """Long table (date, ticker) of the five raw scores on every signal date."""
    raw = FD.fundamentals_dir() / "raw"
    ciks = FD.cik_map(_read(raw / "company_tickers.json") or {})
    dates = ctx.all_signals[ctx.all_signals >= pd.Timestamp("2010-01-01")]
    spy = ctx.etf_close["SPY"]
    cal = ctx.calendar
    parts = []
    for t in ctx.close.columns:
        cik = ciks.get(t)
        if cik is None:
            continue
        concepts = {
            c: FD.concept_records(_read(raw / "concept" / str(cik) / f"{c}.json"))
            for c in FD.CONCEPTS
        }
        v = FD.as_of(FD.company_ratios(concepts), dates)
        sub = _read(raw / "sub" / f"{cik}.json")
        docs = [sub] if sub else []
        for extra in (sub or {}).get("filings", {}).get("files", []):
            d = _read(raw / "sub" / extra["name"])
            if d:
                docs.append(d)
        ear = pd.Series(np.nan, index=dates)
        if docs:
            events = FD.reaction_day(FD.earnings_events(docs), cal)
            r = FD.earnings_reaction(ctx.close[t], spy, events)
            if len(r):
                pos_known = cal.get_indexer(r.index)
                pos_sig = cal.get_indexer(dates)
                j = np.searchsorted(pos_known, pos_sig, side="right") - 1
                ok = (j >= 0) & (pos_sig - pos_known[np.clip(j, 0, None)] <= EAR_MAX_AGE)
                ear = pd.Series(
                    np.where(ok, r.to_numpy()[np.clip(j, 0, None)], np.nan), index=dates
                )
        v["ear"] = ear
        v["ticker"] = t
        parts.append(v.reset_index().rename(columns={"index": "date"}))
    out = pd.concat(parts, ignore_index=True)
    return out.rename(columns={out.columns[0]: "date"})


def factor_matrices(ctx: Any) -> dict[str, pd.DataFrame]:
    if not FACTOR_FILE.exists():
        build_factors(ctx).to_csv(FACTOR_FILE, index=False, compression="gzip")
    long = pd.read_csv(FACTOR_FILE, parse_dates=["date"])
    out = {}
    for col in FUND_COLS + ["ear"]:
        out[col] = long.pivot(index="date", columns="ticker", values=col).reindex(
            columns=ctx.close.columns
        )
    return out


def mean_rank(frames: list[pd.DataFrame], ok: pd.DataFrame, min_count: int) -> pd.DataFrame:
    ranks = [S.pct_rank(f, ok) for f in frames]
    total = sum(r.fillna(0) for r in ranks)
    count = sum(r.notna().astype(int) for r in ranks)
    return (total / count).where(count >= min_count)


def scores(ctx: Any, fm: dict[str, pd.DataFrame]) -> dict[str, pd.DataFrame]:
    dates = fm["gpa"].index
    ok = ctx.ok.loc[dates]
    s = {
        "F1": fm["gpa"],
        "F2": fm["roa"],
        "F3": -fm["accruals"],
        "F4": -fm["asset_growth"],
        "F6": fm["ear"],
    }
    s["F5"] = mean_rank([s["F1"], s["F2"], s["F3"]], ok, 2)
    mom = P.momentum_12_1(ctx.close).loc[dates]
    s["F7"] = mean_rank([s["F5"], s["F6"], mom], ok, 2)
    return s


# --- evaluation -----------------------------------------------------------------------------


class Study:
    def __init__(self) -> None:
        self.ctx = S.Context()
        self.fm = factor_matrices(self.ctx)
        self.scores = scores(self.ctx, self.fm)
        sig = self.ctx.signals
        has_fund = sum(self.fm[c].loc[sig].notna().astype(int) for c in FUND_COLS) > 0
        self.ok_f = self.ctx.ok.loc[sig] & has_fund
        self.hashes = self.ctx.hashes | {"fundamentals/factors.csv.gz": _hash(FACTOR_FILE)}
        self._ewf: dict[float, pd.Series] = {}

    def ew_f(self, cost: float = S.COST) -> pd.Series:
        if cost not in self._ewf:
            self._ewf[cost] = self.ctx.run(
                P.equal_weight(self.ok_f, self.ctx.signals), cost
            ).returns
        return self._ewf[cost]

    def weights(self, sid: str, n: int = S.N_STOCKS) -> pd.DataFrame:
        sig = self.ctx.signals
        score = self.scores[sid].loc[sig]
        ok = self.ctx.ok.loc[sig] & score.notna()
        return P.top_n_weights(score, ok, sig, n)

    def evaluate(self, r: pd.Series, res: P.PortfolioResult, cost: float = S.COST) -> dict:
        out = S.evaluate(self.ctx, r, res, cost)  # vs EW and SPY, bias-adjusted
        d = H.bootstrap_sharpe_diff(r, self.ew_f(cost))
        out["vs_EW_F"] = d | {
            "cagr_diff": S.metrics(r)["cagr"] - S.metrics(self.ew_f(cost))["cagr"]
        }
        out["verdict_skill"] = "skill" if d["lo"] > 0 else "possible" if d["point"] > 0 else "none"
        return out


def _hash(path: Path) -> str:
    import hashlib

    return hashlib.sha256(path.read_bytes()).hexdigest()[:16] if path.exists() else "missing"


def exp_bench(st: Study) -> dict[str, Any]:
    out = S.exp_bench(st.ctx)
    r = st.ew_f()
    out["EW_F"] = {"metrics": S.metrics(r)}
    out["daily"]["EW_F"] = r
    sig = st.ctx.signals
    cov = {}
    for col in FUND_COLS + ["ear"]:
        avail = (st.fm[col].loc[sig].notna() & st.ctx.ok.loc[sig]).sum(axis=1)
        share = avail / st.ctx.ok.loc[sig].sum(axis=1)
        cov[col] = {str(y): float(v) for y, v in share.groupby(share.index.year).mean().items()}
    out["factor_coverage"] = cov
    return out


def make(sid: str) -> Callable[[Study], dict[str, Any]]:
    def run(st: Study) -> dict[str, Any]:
        res = st.ctx.run(st.weights(sid))
        out = st.evaluate(res.returns, res)
        out["daily"] = {sid: res.returns}
        return out

    return run


def exp_robustness(st: Study) -> dict[str, Any]:
    out = {}
    for sid in ("F1", "F2", "F3", "F4", "F5", "F6", "F7"):
        base = json.loads((RESULTS / f"{sid}.json").read_text())
        passed = base["verdict_beats_market"] == "yes"
        checks = {}
        for label, cost, n in (
            ("cost_x2", 2 * S.COST, S.N_STOCKS),
            ("n20", S.COST, 20),
            ("n100", S.COST, 100),
        ):
            res = st.ctx.run(st.weights(sid, n), cost)
            e = S.evaluate(st.ctx, res.returns, res, cost)
            checks[label] = {
                "sharpe_adj_minus_spy": e["vs_SPY_bias_adjusted"]["point"],
                "cagr_adj_minus_spy": e["vs_SPY_bias_adjusted"]["cagr_diff"],
            }
        for name, sp in base["sub_periods"].items():
            checks[f"period_{name}"] = {
                "sharpe_adj_minus_spy": sp["sharpe_adj"] - sp["spy_sharpe"],
                "cagr_adj_minus_spy": sp["cagr_adj"] - sp["spy_cagr"],
            }
        robust = passed and all(
            c["sharpe_adj_minus_spy"] > 0 and c["cagr_adj_minus_spy"] > 0 for c in checks.values()
        )
        out[sid] = {"passed_verdict_2": passed, "checks": checks, "robust": robust}
    return out


EXPERIMENTS: dict[str, tuple[str, Callable[[Study], dict[str, Any]]]] = {
    "BENCH": ("Benchmarks incl. EW-F and factor coverage", exp_bench),
    "F1": ("Gross profitability, top 50", make("F1")),
    "F2": ("Return on assets, top 50", make("F2")),
    "F3": ("Low accruals, top 50", make("F3")),
    "F4": ("Low asset growth, top 50", make("F4")),
    "F5": ("Quality composite (F1-F3), top 50", make("F5")),
    "F6": ("Earnings reaction (post-earnings drift), top 50", make("F6")),
    "F7": ("Quality + earnings reaction + momentum, top 50", make("F7")),
    "C": ("Robustness: doubled costs, 20/100 stocks, sub-periods", exp_robustness),
}


def log(line: str) -> None:
    with open(HERE / "LOG.md", "a", encoding="utf-8") as f:
        f.write(f"- {datetime.now():%Y-%m-%d %H:%M} {line}\n")
    print(line)


def save(eid: str, desc: str, out: dict[str, Any], st: Study, seconds: float) -> None:
    DAILY.mkdir(parents=True, exist_ok=True)
    daily = out.pop("daily", None)
    if daily:
        pd.DataFrame(daily).to_csv(DAILY / f"{eid}.csv.gz", compression="gzip")
    record = {
        "id": eid,
        "description": desc,
        "finished": datetime.now().isoformat(timespec="seconds"),
        "seconds": round(seconds, 1),
        "git_commit": S.git_commit(),
        "data_hashes": st.hashes,
        **out,
    }
    (RESULTS / f"{eid}.json").write_text(json.dumps(S.to_jsonable(record), indent=2))


def leaderboard() -> None:
    rows = []
    for sid in ("F1", "F2", "F3", "F4", "F5", "F6", "F7"):
        f = RESULTS / f"{sid}.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        m, a, e, s = (
            r["metrics"],
            r["metrics_bias_adjusted"],
            r["vs_EW_F"],
            r["vs_SPY_bias_adjusted"],
        )
        rows.append(
            f"| {sid} | {r['description']} | {m['sharpe']:.2f} | {m['cagr']:.1%} | "
            f"{a['cagr']:.1%} | {r['spy']['cagr']:.1%} | "
            f"{e['point']:+.2f} [{e['lo']:+.2f}, {e['hi']:+.2f}] | "
            f"{s['point']:+.2f} [{s['lo']:+.2f}, {s['hi']:+.2f}] | {r['verdict_skill']} | "
            f"{r['verdict_beats_market']} |"
        )
    text = [
        "# Fundamentals leaderboard",
        "",
        "Test period 2012-01-03 to 2026-12-04; 0.10% cost per traded value. Protocol in "
        "[PLAN.md](PLAN.md).",
        "",
        "| ID | Strategy | Sharpe | CAGR | CAGR bias-adj. | SPY CAGR | ΔSharpe vs EW-F [90%] | "
        "ΔSharpe adj. vs SPY [90%] | Skill | Beats SPY |",
        "|---|---|---|---|---|---|---|---|---|---|",
        *rows,
    ]
    (HERE / "LEADERBOARD.md").write_text("\n".join(text) + "\n", encoding="utf-8")


def summary(eid: str, out: dict[str, Any]) -> str:
    if eid == "BENCH":
        return S.summary_line("BENCH", out) + f"; EW-F {out['EW_F']['metrics']['cagr']:.1%}"
    if eid == "C":
        return "C: robust = " + ", ".join(f"{k}:{v['robust']}" for k, v in out.items())
    e = out["vs_EW_F"]
    return (
        f"{eid}: Sharpe {out['metrics']['sharpe']:.2f}, CAGR {out['metrics']['cagr']:.1%} "
        f"(bias-adj {out['metrics_bias_adjusted']['cagr']:.1%} vs SPY {out['spy']['cagr']:.1%}); "
        f"vs EW-F {e['point']:+.2f} [{e['lo']:+.2f}, {e['hi']:+.2f}] -> skill "
        f"{out['verdict_skill']}; beats SPY {out['verdict_beats_market']}"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--download", action="store_true")
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--only")
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args(argv)
    if args.download:
        ctx = S.Context()
        FD.snapshot(list(ctx.close.columns))
        return 0
    if args.list:
        for eid, (desc, _) in EXPERIMENTS.items():
            done = "done" if (RESULTS / f"{eid}.json").exists() else "todo"
            print(f"{eid:6s} {done:5s} {desc}")
        return 0
    ids = [i for i in (list(EXPERIMENTS) if args.all else (args.only or "").split(",")) if i]
    if not ids or any(i not in EXPERIMENTS for i in ids):
        print(f"unknown or no experiments: {ids}", file=sys.stderr)
        return 2
    if not (FD.fundamentals_dir() / "raw" / "company_tickers.json").exists():
        print("no SEC data yet: run with --download first (needs SEC_USER_AGENT)", file=sys.stderr)
        return 2
    todo = [i for i in ids if args.force or not (RESULTS / f"{i}.json").exists()]
    if not todo:
        leaderboard()
        print("nothing to do")
        return 0
    RESULTS.mkdir(parents=True, exist_ok=True)
    st = Study()
    failures = 0
    for eid in todo:
        desc, fn = EXPERIMENTS[eid]
        t0 = time.time()
        try:
            out = fn(st)
        except Exception:  # noqa: BLE001
            failures += 1
            log(f"{eid}: FAILED\n```\n{traceback.format_exc()}```")
            continue
        line = summary(eid, out)
        save(eid, desc, out, st, time.time() - t0)
        leaderboard()
        log(line)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
