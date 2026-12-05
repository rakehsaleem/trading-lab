"""
Runner for the stock-selection study. Protocol and status: experiments/stocks/PLAN.md.

    python experiments/stocks/run.py --list         # experiments and whether they are done
    python experiments/stocks/run.py --all          # run everything not yet done (resumable)
    python experiments/stocks/run.py --only S1,S2   # run selected experiments
    python experiments/stocks/run.py --only S1 --force

Each finished experiment writes results/<ID>.json (metrics, verdicts, data hashes, git commit)
and results/daily/<ID>.csv.gz (daily net returns), regenerates LEADERBOARD.md and appends a
line to LOG.md.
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
from trading_lab.research import portfolio as P
from trading_lab.research import study_data
from trading_lab.research import universe as U

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
DAILY = RESULTS / "daily"

# Fixed in PLAN.md
FIRST_SIGNAL = pd.Timestamp("2009-12-31")
START = pd.Timestamp("2010-01-04")
SUB_PERIODS = {"2010-2017": ("2010-01-01", "2017-12-31"), "2018-2026": ("2018-01-01", "2026-12-31")}
N_STOCKS = 50
COST = 0.001
ML_TRAIN_START = pd.Timestamp("2000-01-01")


# --- data -----------------------------------------------------------------------------------


class Context:
    def __init__(self) -> None:
        rows = U.load_membership_rows()
        members, px = U.member_prices(rows, U.load_prices())
        etf = {}
        for sym in ("SPY", "RSP"):
            df = study_data._read(sym)
            df.index = pd.DatetimeIndex(study_data.trading_date(df["time"]))
            etf[sym] = df
        cal = etf["SPY"].index.intersection(px["close"].index)
        self.calendar = cal
        self.close = px["close"].reindex(cal)
        self.open = px["open"].reindex(cal)
        self.volume = px["volume"].reindex(cal)
        self.members = members.reindex(cal, fill_value=False)
        self.etf_close = pd.DataFrame({s: etf[s]["close"].reindex(cal) for s in etf})
        self.etf_open = pd.DataFrame({s: etf[s]["open"].reindex(cal) for s in etf})
        self.ok = P.eligible(self.close, self.members)
        ends = P.month_end_dates(cal)
        self.all_signals = ends[ends < cal[-1]]
        self.signals = self.all_signals[self.all_signals >= FIRST_SIGNAL]
        self.hashes = U.file_hashes() | {
            f"study/{k}": v
            for k, v in study_data.file_hashes().items()
            if k in ("SPY.csv", "RSP.csv")
        }
        self._bench: dict[str, pd.Series] = {}

    # Benchmarks are cheap to compute and reused by every experiment.
    def bench(self, name: str, cost: float = COST) -> pd.Series:
        key = f"{name}@{cost}"
        if key not in self._bench:
            if name in ("SPY", "RSP"):
                t = pd.DataFrame({name: [1.0]}, index=[self.signals[0]])
                r = P.simulate_portfolio(t, self.etf_open, self.etf_close, cost, START).returns
            elif name == "EW":
                r = self.run(P.equal_weight(self.ok, self.signals), cost).returns
            else:
                raise KeyError(name)
            self._bench[key] = r
        return self._bench[key]

    def bias(self, cost: float = COST) -> pd.Series:
        """Estimated daily survivorship bias: EW (available stocks) minus RSP (all members)."""
        return self.bench("EW", cost) - self.bench("RSP", cost)

    def run(self, targets: pd.DataFrame, cost: float = COST) -> P.PortfolioResult:
        return P.simulate_portfolio(targets, self.open, self.close, cost, START)


# --- strategies -----------------------------------------------------------------------------


def pct_rank(score: pd.DataFrame, ok: pd.DataFrame) -> pd.DataFrame:
    return score.where(ok).rank(axis=1, pct=True)


def score_s1(ctx: Context) -> pd.DataFrame:
    return P.momentum_12_1(ctx.close)


def score_s2(ctx: Context) -> pd.DataFrame:
    return P.reversal_1m(ctx.close)


def score_s3(ctx: Context) -> pd.DataFrame:
    return P.low_volatility(ctx.close)


def score_s4(ctx: Context) -> pd.DataFrame:
    return (pct_rank(score_s1(ctx), ctx.ok) + pct_rank(score_s3(ctx), ctx.ok)) / 2


def spy_trend_on(ctx: Context, dates: pd.DatetimeIndex) -> pd.Series:
    spy = ctx.etf_close["SPY"]
    return (spy > spy.rolling(200, min_periods=200).mean()).loc[dates]


def weights_for(
    ctx: Context, sid: str, n: int = N_STOCKS, dates: pd.DatetimeIndex | None = None
) -> pd.DataFrame:
    dates = ctx.signals if dates is None else dates
    if sid == "S6":
        score = ml_scores(ctx)
        return P.top_n_weights(score, ctx.ok.loc[score.index], score.index, n)
    base = {"S1": score_s1, "S2": score_s2, "S3": score_s3, "S4": score_s4, "S5": score_s1}[sid]
    w = P.top_n_weights(base(ctx), ctx.ok, dates, n)
    if sid == "S5":
        w = w.mul(spy_trend_on(ctx, dates).astype(float), axis=0)
    return w


# --- S6: machine-learning ranker -------------------------------------------------------------

ML_FEATURES = [
    "r5", "r21", "r63", "r126", "r252", "mom_12_1", "vol21", "vol63", "vol252",
    "dist_high", "beta252", "volume_ratio", "log_dollar_volume",
]  # fmt: skip


def ml_feature_frames(ctx: Context) -> dict[str, pd.DataFrame]:
    c, v = ctx.close, ctx.volume
    r, _ = P.clean_returns(c.pct_change(fill_method=None))
    m = ctx.etf_close["SPY"].pct_change()
    f = {f"r{k}": c / c.shift(k) - 1 for k in (5, 21, 63, 126, 252)}
    f["mom_12_1"] = P.momentum_12_1(c)
    for k in (21, 63, 252):
        f[f"vol{k}"] = r.rolling(k, min_periods=int(k * 0.8)).std()
    f["dist_high"] = c / c.rolling(252, min_periods=200).max() - 1
    mean_rm = r.mul(m, axis=0).rolling(252, min_periods=200).mean()
    cov = mean_rm - r.rolling(252, min_periods=200).mean().mul(
        m.rolling(252, min_periods=200).mean(), axis=0
    )
    f["beta252"] = cov.div(m.rolling(252, min_periods=200).var(ddof=0), axis=0)
    f["volume_ratio"] = v.rolling(21).mean() / v.rolling(252, min_periods=200).mean()
    f["log_dollar_volume"] = np.log(
        (c * v).rolling(63, min_periods=50).mean().where(lambda x: x > 0)
    )
    return f


def ml_panel(ctx: Context) -> pd.DataFrame:
    """One row per (month-end, eligible stock): ranked features and next-month target."""
    dates = ctx.all_signals[ctx.all_signals >= ML_TRAIN_START]
    feats = ml_feature_frames(ctx)
    ok = ctx.ok.loc[dates]
    parts = {}
    for name, frame in feats.items():
        parts[name] = pct_rank(frame.loc[dates], ok).stack()
    nxt = ctx.close.loc[dates].shift(-1) / ctx.close.loc[dates] - 1
    parts["fwd_return"] = nxt.where(ok).stack()
    parts["target"] = pct_rank(nxt, ok).stack()
    panel = pd.DataFrame(parts)
    panel.index.names = ["date", "ticker"]
    label_end = pd.Series(list(dates[1:]) + [pd.NaT], index=dates)
    panel["label_end"] = panel.index.get_level_values("date").map(label_end)
    return panel.dropna(subset=["mom_12_1"])


_ML_CACHE: dict[str, Any] = {}


def ml_scores(ctx: Context) -> pd.DataFrame:
    """Out-of-sample predictions on each test signal date (rows) for each stock (columns)."""
    if "scores" in _ML_CACHE:
        return _ML_CACHE["scores"]
    from trading_lab.research.models import xgb_regressor

    panel = ml_panel(ctx)
    test_dates = ctx.signals
    trade_year = pd.Series(
        [ctx.calendar[ctx.calendar.searchsorted(d, side="right")].year for d in test_dates],
        index=test_dates,
    )
    preds, ics, folds = [], [], []
    for year, group in trade_year.groupby(trade_year):
        first = group.index[0]
        train = panel[(panel["label_end"] <= first) & panel["target"].notna()]
        model = xgb_regressor(max_depth=3, n_estimators=200, learning_rate=0.05, random_state=0)
        model.set_params(subsample=0.8)
        model.fit(train[ML_FEATURES], train["target"])
        test = panel[panel.index.get_level_values("date").isin(group.index)]
        p = pd.Series(model.predict(test[ML_FEATURES]), index=test.index)
        preds.append(p)
        for d, g in test.groupby(level="date"):
            if g["fwd_return"].notna().sum() > 20:
                ics.append(p.loc[d].corr(g["fwd_return"].droplevel(0), method="spearman"))
        folds.append({"trade_year": int(year), "train_rows": len(train), "test_dates": len(group)})
    scores = pd.concat(preds).unstack("ticker").reindex(columns=ctx.close.columns)
    ic = pd.Series(ics, dtype=float)
    _ML_CACHE.update(
        scores=scores,
        diagnostics={
            "rank_ic_mean": float(ic.mean()),
            "rank_ic_t": float(ic.mean() / ic.std() * np.sqrt(len(ic))),
            "months": int(len(ic)),
            "share_positive_ic": float((ic > 0).mean()),
            "folds": folds,
        },
    )
    return scores


# --- evaluation -----------------------------------------------------------------------------


def years(r: pd.Series) -> float:
    return len(r) / 252


def metrics(r: pd.Series) -> dict[str, float]:
    m = performance(r)
    m["volatility"] = float(r.std() * np.sqrt(252))
    return m


def window(r: pd.Series, period: tuple[str, str]) -> pd.Series:
    return r.loc[period[0] : period[1]]


def evaluate(
    ctx: Context, r: pd.Series, res: P.PortfolioResult | None = None, cost: float = COST
) -> dict[str, Any]:
    spy, ew = ctx.bench("SPY", cost), ctx.bench("EW", cost)
    adj = r - ctx.bias(cost)
    out: dict[str, Any] = {
        "metrics": metrics(r),
        "metrics_bias_adjusted": metrics(adj),
        "spy": metrics(spy),
    }
    if res is not None:
        out["turnover_per_year"] = float(res.turnover.sum() / years(r))
        out["avg_holdings"] = float(res.holdings.mean())
    d_ew = H.bootstrap_sharpe_diff(r, ew)
    d_spy_adj = H.bootstrap_sharpe_diff(adj, spy)
    d_spy_raw = H.bootstrap_sharpe_diff(r, spy)
    out["vs_EW"] = d_ew | {"cagr_diff": out["metrics"]["cagr"] - metrics(ew)["cagr"]}
    out["vs_SPY_bias_adjusted"] = d_spy_adj | {
        "cagr_diff": out["metrics_bias_adjusted"]["cagr"] - out["spy"]["cagr"]
    }
    out["vs_SPY_unadjusted"] = d_spy_raw | {
        "cagr_diff": out["metrics"]["cagr"] - out["spy"]["cagr"]
    }
    out["verdict_skill"] = (
        "skill" if d_ew["lo"] > 0 else "possible" if d_ew["point"] > 0 else "none"
    )
    beats = d_spy_adj["lo"] > 0 and out["vs_SPY_bias_adjusted"]["cagr_diff"] > 0
    out["verdict_beats_market"] = "yes" if beats else "no"
    out["sub_periods"] = {
        name: {
            "sharpe": metrics(window(r, p))["sharpe"],
            "cagr": metrics(window(r, p))["cagr"],
            "sharpe_adj": metrics(window(adj, p))["sharpe"],
            "cagr_adj": metrics(window(adj, p))["cagr"],
            "spy_sharpe": metrics(window(spy, p))["sharpe"],
            "spy_cagr": metrics(window(spy, p))["cagr"],
        }
        for name, p in SUB_PERIODS.items()
    }
    yearly = (1 + r).groupby(r.index.year).prod() - 1
    spy_y = (1 + spy).groupby(spy.index.year).prod() - 1
    out["years_beating_spy"] = f"{int((yearly > spy_y).sum())}/{len(yearly)}"
    out["yearly_returns"] = {int(k): float(v) for k, v in yearly.items()}
    return out


# --- experiments ----------------------------------------------------------------------------


def exp_bench(ctx: Context) -> dict[str, Any]:
    out: dict[str, Any] = {"daily": {}}
    for name in ("SPY", "RSP", "EW"):
        r = ctx.bench(name)
        out[name] = {"metrics": metrics(r)} | {
            "sub_periods": {k: metrics(window(r, p)) for k, p in SUB_PERIODS.items()}
        }
        out["daily"][name] = r
    bias = ctx.bias()
    out["bias_estimate"] = {
        "mean_annual": float(bias.mean() * 252),
        "cagr_EW_minus_RSP": out["EW"]["metrics"]["cagr"] - out["RSP"]["metrics"]["cagr"],
        "sub_periods": {
            k: metrics(window(ctx.bench("EW"), p))["cagr"]
            - metrics(window(ctx.bench("RSP"), p))["cagr"]
            for k, p in SUB_PERIODS.items()
        },
    }
    eligible_counts = ctx.ok.loc[ctx.signals].sum(axis=1)
    out["eligible_stocks"] = {
        "min": int(eligible_counts.min()),
        "median": float(eligible_counts.median()),
        "max": int(eligible_counts.max()),
    }
    return out


def make_strategy(sid: str) -> Callable[[Context], dict[str, Any]]:
    def run(ctx: Context) -> dict[str, Any]:
        w = weights_for(ctx, sid)
        res = ctx.run(w)
        out = evaluate(ctx, res.returns, res)
        if sid == "S6":
            out["ml_diagnostics"] = _ML_CACHE["diagnostics"]
        if sid == "S5":
            out["share_of_months_in_cash"] = float((w.sum(axis=1) == 0).mean())
        out["daily"] = {sid: res.returns}
        return out

    return run


def exp_robustness(ctx: Context) -> dict[str, Any]:
    """Phase C for every strategy (the verdict only counts for those passing verdict 2)."""
    out: dict[str, Any] = {}
    for sid in ("S1", "S2", "S3", "S4", "S5", "S6"):
        res_file = RESULTS / f"{sid}.json"
        passed = json.loads(res_file.read_text())["verdict_beats_market"] == "yes"
        checks = {}
        for label, kwargs in (
            ("cost_x2", {"cost": 2 * COST}),
            ("n20", {"n": 20}),
            ("n100", {"n": 100}),
        ):
            cost = kwargs.get("cost", COST)
            res = ctx.run(weights_for(ctx, sid, n=kwargs.get("n", N_STOCKS)), cost)
            e = evaluate(ctx, res.returns, res, cost)
            checks[label] = {
                "sharpe_adj_minus_spy": e["vs_SPY_bias_adjusted"]["point"],
                "sharpe_adj_minus_spy_lo": e["vs_SPY_bias_adjusted"]["lo"],
                "cagr_adj_minus_spy": e["vs_SPY_bias_adjusted"]["cagr_diff"],
                "sharpe_minus_EW": e["vs_EW"]["point"],
            }
        base = json.loads(res_file.read_text())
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


EXPERIMENTS: dict[str, tuple[str, Callable[[Context], dict[str, Any]]]] = {
    "BENCH": ("Benchmarks SPY, RSP, EW and survivorship-bias estimate", exp_bench),
    "S1": ("Momentum 12-1, top 50", make_strategy("S1")),
    "S2": ("Short-term reversal 1m, top 50", make_strategy("S2")),
    "S3": ("Low volatility 252d, top 50", make_strategy("S3")),
    "S4": ("Momentum + low volatility rank, top 50", make_strategy("S4")),
    "S5": ("Momentum with SPY 200-day trend filter", make_strategy("S5")),
    "S6": ("XGBoost next-month rank model, top 50", make_strategy("S6")),
    "C": ("Robustness: doubled costs, 20/100 stocks, sub-periods", exp_robustness),
}


# --- bookkeeping ----------------------------------------------------------------------------


def git_commit() -> str:
    try:
        return subprocess.check_output(["git", "rev-parse", "--short", "HEAD"], text=True).strip()
    except Exception:  # noqa: BLE001
        return "unknown"


def log(line: str) -> None:
    stamp = datetime.now().strftime("%Y-%m-%d %H:%M")
    with open(HERE / "LOG.md", "a", encoding="utf-8") as f:
        f.write(f"- {stamp} {line}\n")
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
    RESULTS.mkdir(parents=True, exist_ok=True)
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
        **out,
    }
    (RESULTS / f"{eid}.json").write_text(json.dumps(to_jsonable(record), indent=2))


def leaderboard() -> None:
    rows = []
    bench = RESULTS / "BENCH.json"
    if bench.exists():
        b = json.loads(bench.read_text())
        for name in ("SPY", "RSP", "EW"):
            m = b[name]["metrics"]
            rows.append(
                f"| {name} | benchmark | {m['sharpe']:.2f} | {m['cagr']:.1%} | "
                f"{m['max_drawdown']:.0%} | | | | | |"
            )
    for sid in ("S1", "S2", "S3", "S4", "S5", "S6"):
        f = RESULTS / f"{sid}.json"
        if not f.exists():
            continue
        r = json.loads(f.read_text())
        m, a = r["metrics"], r["metrics_bias_adjusted"]
        e, s = r["vs_EW"], r["vs_SPY_bias_adjusted"]
        rows.append(
            f"| {sid} | {r['description']} | {m['sharpe']:.2f} | {m['cagr']:.1%} | "
            f"{m['max_drawdown']:.0%} | {a['cagr']:.1%} | "
            f"{e['point']:+.2f} [{e['lo']:+.2f}, {e['hi']:+.2f}] | "
            f"{s['point']:+.2f} [{s['lo']:+.2f}, {s['hi']:+.2f}] | {r['verdict_skill']} | "
            f"{r['verdict_beats_market']} |"
        )
    text = [
        "# Stock-selection leaderboard",
        "",
        "Test period 2010-01-04 to the last bar; 0.10% cost per traded value. Generated by "
        "`run.py`; protocol in [PLAN.md](PLAN.md).",
        "",
        "| ID | Strategy | Sharpe | CAGR | Max DD | CAGR bias-adj. | ΔSharpe vs EW [90%] | "
        "ΔSharpe adj. vs SPY [90%] | Skill | Beats SPY |",
        "|---|---|---|---|---|---|---|---|---|---|",
        *rows,
    ]
    if bench.exists():
        be = json.loads(bench.read_text())["bias_estimate"]
        text += [
            "",
            f"Estimated survivorship bias (EW minus RSP CAGR): {be['cagr_EW_minus_RSP']:+.1%} "
            "a year; subtracted day by day for the bias-adjusted columns.",
        ]
    (HERE / "LEADERBOARD.md").write_text("\n".join(text) + "\n", encoding="utf-8")


def summary_line(eid: str, out: dict[str, Any]) -> str:
    if eid == "BENCH":
        return (
            f"BENCH: SPY Sharpe {out['SPY']['metrics']['sharpe']:.2f} CAGR "
            f"{out['SPY']['metrics']['cagr']:.1%}; EW {out['EW']['metrics']['cagr']:.1%}; RSP "
            f"{out['RSP']['metrics']['cagr']:.1%}; bias estimate "
            f"{out['bias_estimate']['cagr_EW_minus_RSP']:+.1%}/yr"
        )
    if eid == "C":
        return "C: robust = " + ", ".join(f"{k}:{v['robust']}" for k, v in out.items())
    return (
        f"{eid}: Sharpe {out['metrics']['sharpe']:.2f}, CAGR {out['metrics']['cagr']:.1%} "
        f"(bias-adj {out['metrics_bias_adjusted']['cagr']:.1%} vs SPY "
        f"{out['spy']['cagr']:.1%}); vs EW {out['vs_EW']['point']:+.2f} "
        f"[{out['vs_EW']['lo']:+.2f}, {out['vs_EW']['hi']:+.2f}] -> skill "
        f"{out['verdict_skill']}; beats SPY {out['verdict_beats_market']}"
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
            print(f"{eid:6s} {done:5s} {desc}")
        return 0
    ids = list(EXPERIMENTS) if args.all else (args.only or "").split(",")
    ids = [i for i in ids if i]
    unknown = [i for i in ids if i not in EXPERIMENTS]
    if unknown or not ids:
        print(f"unknown or no experiments: {unknown}", file=sys.stderr)
        return 2
    todo = [i for i in ids if args.force or not (RESULTS / f"{i}.json").exists()]
    if not todo:
        print("nothing to do")
        leaderboard()
        return 0
    ctx = Context()
    failures = 0
    for eid in todo:
        desc, fn = EXPERIMENTS[eid]
        t0 = time.time()
        try:
            out = fn(ctx)
        except Exception:  # noqa: BLE001 - record and continue with the next experiment
            failures += 1
            log(f"{eid}: FAILED\n```\n{traceback.format_exc()}```")
            continue
        line = summary_line(eid, out)
        save(eid, desc, out, ctx, time.time() - t0)
        leaderboard()
        log(line)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
