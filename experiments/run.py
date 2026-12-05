"""
Runner for the improvement study. Protocol and status: experiments/PLAN.md.

    python experiments/run.py --list            # show experiments and whether they are done
    python experiments/run.py --all             # run everything not yet done (resumable)
    python experiments/run.py --only E1a,E1b    # run selected experiments (skips done ones)
    python experiments/run.py --only E1a --force

Each finished experiment writes:
    experiments/results/<ID>.json            metrics, verdicts, config, data hashes, git commit
    experiments/results/daily/<ID>.csv.gz    daily target positions and net returns
and regenerates experiments/LEADERBOARD.md and appends a line to experiments/LOG.md.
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

from trading_lab.baselines import trend_signal
from trading_lab.features import FEATURE_COLUMNS, WARMUP_BARS, compute_features
from trading_lab.research import harness as H
from trading_lab.research import models as M
from trading_lab.research.extra_features import (
    calendar_features,
    macro_features,
    matrix_profile_features,
    realized_vol,
    volatility_features,
)
from trading_lab.research.study_data import (
    file_hashes,
    load_external_closes,
    load_spy,
    snapshot,
    study_dir,
)
from trading_lab.research.targets_sizing import (
    target_direction,
    target_large_drop,
    target_triple_barrier,
    target_vol_adjusted_return,
    vol_target_weight,
)

HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"
DAILY = RESULTS / "daily"
HORIZON = 5

VOL = ["vix", "vix_term", "vix_chg_5", "vol_of_vol", "rv_ratio_5_60", "vix_rv_spread"]
MACRO = ["curve_slope", "curve_chg_20", "credit_mom_20", "dollar_ret_20", "breadth_mom_20"]
CAL = ["turn_of_month", "day_of_week", "month"]
MP = ["mp_discord_20", "mp_motif_ret_20", "mp_discord_60", "mp_motif_ret_60"]


# --------------------------------------------------------------------------- data


def build_frame() -> pd.DataFrame:
    """SPY bars + every candidate feature and target, one row per trading day."""
    snapshot()
    spy = load_spy()
    ext = load_external_closes(spy["time"])
    close = spy["close"]
    mp_cache = study_dir() / "mp_features.csv"
    if mp_cache.exists():
        mp = pd.read_csv(mp_cache)
    else:
        mp = matrix_profile_features(close)
        mp.to_csv(mp_cache, index=False)
    vol20 = realized_vol(close, 20)
    frame = pd.concat(
        [
            compute_features(spy),
            volatility_features(close, ext),
            macro_features(close, ext),
            calendar_features(spy["time"]),
            mp.set_index(spy.index),
        ],
        axis=1,
    )
    frame["trend"] = trend_signal(close, 200)
    frame["vt_weight"] = vol_target_weight(close, target_vol=0.15, span=20, cap=1.0)
    frame["vol20"] = vol20
    frame["y_dir"] = target_direction(close, HORIZON)
    frame["y_drop"] = target_large_drop(close, HORIZON, -0.02)
    frame["y_tb"] = target_triple_barrier(close, HORIZON, vol20, k=1.0)
    frame["y_voladj"] = target_vol_adjusted_return(close, HORIZON, vol20)
    frame = frame.iloc[WARMUP_BARS:]
    frame = frame.dropna(subset=FEATURE_COLUMNS).reset_index(drop=True)
    return frame


class Context:
    def __init__(self) -> None:
        self.frame = build_frame()
        self.oos = H.oos_index(self.frame)
        self._bench: dict[str, pd.DataFrame] = {}

    def positions(self, values: pd.Series | float) -> pd.Series:
        if np.isscalar(values):
            return pd.Series(float(values), index=self.oos)
        return values.loc[self.oos].astype(float)

    def returns(self, positions: pd.Series) -> pd.DataFrame:
        return H.returns_from_positions(self.frame, positions)

    def bench(self, name: str) -> pd.DataFrame:
        """BH, TR or E0 daily returns (E0 is loaded from its saved result when available)."""
        if name not in self._bench:
            if name == "BH":
                self._bench[name] = self.returns(self.positions(1.0))
            elif name == "TR":
                self._bench[name] = self.returns(self.positions(self.frame["trend"]))
            elif name == "BH_vt":
                self._bench[name] = self.returns(self.positions(self.frame["vt_weight"]))
            elif name == "E0":
                saved = DAILY / "E0.csv.gz"
                if saved.exists():
                    d = pd.read_csv(saved)
                    d = d[d["strategy"] == "E0"].set_index("row")
                    self._bench[name] = self.returns(d["target_position"].rename(None))
                else:
                    p = model_predictions(self, FEATURE_COLUMNS, "y_dir", M.xgb_classifier)
                    self._bench[name] = self.returns(self.positions(p.values >= 0.5))
            else:
                raise KeyError(name)
        return self._bench[name]


def model_predictions(
    ctx: Context,
    features: list[str],
    label: str,
    factory: Callable[[], Any],
    task: str = "classification",
    train_mask: pd.Series | None = None,
) -> H.Predictions:
    return H.walk_forward_predict(ctx.frame, features, label, factory, task, train_mask)


def candidate(
    ctx: Context, name: str, positions: pd.Series, comparator: str, auc: float | None = None
) -> dict[str, Any]:
    rets = ctx.returns(positions)
    comp = ctx.bench(comparator)
    out = H.evaluate_candidate(rets, comp, auc)
    out.update(
        {
            "name": name,
            "comparator": comparator,
            "yearly_returns": {int(k): float(v) for k, v in H.yearly_returns(rets).items()},
        }
    )
    out["_returns"] = rets
    return out


def model_experiment(
    ctx: Context,
    name: str,
    features: list[str],
    factory: Callable[[], Any] = M.xgb_classifier,
    comparators: tuple[str, ...] = ("E0",),
) -> dict[str, Any]:
    p = model_predictions(ctx, features, "y_dir", factory)
    metrics = H.classification_metrics(
        p.values.loc[ctx.oos], ctx.frame.loc[ctx.oos, "y_dir"], p.folds, ctx.frame
    )
    pos = ctx.positions(p.values >= 0.5)
    cands = [candidate(ctx, name, pos, c, metrics["roc_auc"]) for c in comparators]
    return {
        "features": features,
        "prediction_metrics": metrics,
        "candidates": cands,
        "fold_info": p.info,
    }


# --------------------------------------------------------------------------- experiments


def exp_bench(ctx: Context) -> dict[str, Any]:
    return {
        "title": "Benchmarks: 200-day trend rule vs buy-and-hold",
        "candidates": [candidate(ctx, "TR", ctx.positions(ctx.frame["trend"]), "BH")],
    }


def exp_e0(ctx: Context) -> dict[str, Any]:
    out = model_experiment(ctx, "E0", FEATURE_COLUMNS, comparators=("BH", "TR"))
    return {"title": "Baseline model: 11 price features, XGBoost depth 3", **out}


def exp_e1a(ctx: Context) -> dict[str, Any]:
    return {
        "title": "Volatility-regime features",
        **model_experiment(ctx, "E1a", FEATURE_COLUMNS + VOL),
    }


def exp_e1b(ctx: Context) -> dict[str, Any]:
    w = ctx.frame["vt_weight"]
    return {
        "title": "Volatility targeting (15% annual), no model",
        "candidates": [
            candidate(ctx, "BH_voltarget", ctx.positions(w), "BH"),
            candidate(ctx, "TR_voltarget", ctx.positions(ctx.frame["trend"] * w), "TR"),
        ],
    }


def exp_e1c(ctx: Context) -> dict[str, Any]:
    """Diagnostic: how BH, TR and E0 behave in low / mid / high VIX regimes."""
    f = ctx.frame
    vix = f["vix"]
    lo = vix.expanding(252).quantile(1 / 3)
    hi = vix.expanding(252).quantile(2 / 3)
    regime = pd.Series(
        np.where(vix > hi, "high", np.where(vix > lo, "mid", "low")), index=f.index
    ).where(lo.notna())
    # Day t's return is earned by a position chosen at t-1, so it is grouped by the regime
    # known at t-1. (Grouping by VIX at t would peek: VIX falls on days the market rises.)
    regime_prev = regime.shift(1)
    p = model_predictions(ctx, FEATURE_COLUMNS, "y_dir", M.xgb_classifier)
    rows = []
    for name in ("low", "mid", "high"):
        idx = ctx.oos[(regime_prev.loc[ctx.oos] == name).to_numpy()]
        pidx = ctx.oos[(regime.loc[ctx.oos] == name).to_numpy()]  # predictions made at t
        row = {
            "regime": name,
            "days": int(len(idx)),
            "share_up_5d": float(f.loc[idx, "y_dir"].mean()),
        }
        for b in ("BH", "TR", "E0"):
            r = ctx.bench(b).loc[idx, "return"]
            row[f"{b}_ann_return"] = float(r.mean() * 252)
            row[f"{b}_sharpe"] = float(r.mean() / r.std() * np.sqrt(252)) if r.std() else 0.0
        y, prob = f.loc[pidx, "y_dir"], p.values.loc[pidx]
        ok = y.notna()
        from sklearn.metrics import roc_auc_score

        row["E0_auc"] = float(roc_auc_score(y[ok].astype(int), prob[ok]))
        rows.append(row)
    return {"title": "Diagnostic: results by VIX regime", "diagnostics": {"by_regime": rows}}


def exp_e2a(ctx: Context) -> dict[str, Any]:
    return {
        "title": "Cross-asset / macro features",
        **model_experiment(ctx, "E2a", FEATURE_COLUMNS + MACRO),
    }


def exp_e2b(ctx: Context) -> dict[str, Any]:
    return {"title": "Calendar features", **model_experiment(ctx, "E2b", FEATURE_COLUMNS + CAL)}


def _meta(ctx: Context) -> tuple[H.Predictions, dict[str, Any]]:
    f = ctx.frame
    p = model_predictions(
        ctx, FEATURE_COLUMNS, "y_dir", M.xgb_classifier, train_mask=f["trend"] == 1
    )
    on = ctx.oos[(f.loc[ctx.oos, "trend"] == 1).to_numpy()]
    metrics = H.classification_metrics(p.values.loc[on], f.loc[on, "y_dir"], p.folds, f)
    return p, metrics


def exp_e3a(ctx: Context) -> dict[str, Any]:
    p, m = _meta(ctx)
    pos = ctx.positions(ctx.frame["trend"] * (p.values >= 0.5))
    return {
        "title": "Meta-labeling: filter trend signals with P >= 0.5",
        "prediction_metrics": m,
        "candidates": [candidate(ctx, "E3a", pos, "TR", m["roc_auc"])],
    }


def exp_e3b(ctx: Context) -> dict[str, Any]:
    p, m = _meta(ctx)
    pos = ctx.positions(ctx.frame["trend"] * p.values)
    return {
        "title": "Meta-labeling: size trend signals by P",
        "prediction_metrics": m,
        "candidates": [candidate(ctx, "E3b", pos, "TR", m["roc_auc"])],
    }


def exp_e4a(ctx: Context) -> dict[str, Any]:
    f = ctx.frame
    p = model_predictions(ctx, FEATURE_COLUMNS, "y_drop", M.xgb_classifier)
    m = H.classification_metrics(p.values.loc[ctx.oos], f.loc[ctx.oos, "y_drop"], p.folds, f)
    year = pd.DatetimeIndex(f.loc[ctx.oos, "time"]).tz_convert("America/New_York").year
    threshold = pd.Series(2 * p.folds["train_base_rate"].reindex(year).to_numpy(), index=ctx.oos)
    pos = ctx.positions((p.values.loc[ctx.oos] <= threshold).astype(float))
    return {
        "title": "Target: large drop (< -2% in 5 days); flat when risk is high",
        "prediction_metrics": m,
        "candidates": [candidate(ctx, "E4a", pos, "BH", m["roc_auc"])],
    }


def exp_e4b(ctx: Context) -> dict[str, Any]:
    f = ctx.frame
    p = model_predictions(ctx, FEATURE_COLUMNS, "y_tb", M.xgb_classifier)
    m = H.classification_metrics(p.values.loc[ctx.oos], f.loc[ctx.oos, "y_tb"], p.folds, f)
    pos = ctx.positions(p.values >= 0.5)
    return {
        "title": "Target: triple barrier (±1 sigma, 5 days)",
        "prediction_metrics": m,
        "candidates": [candidate(ctx, "E4b", pos, "E0", m["roc_auc"])],
    }


def exp_e4c(ctx: Context) -> dict[str, Any]:
    f = ctx.frame
    p = model_predictions(ctx, FEATURE_COLUMNS, "y_voladj", M.xgb_regressor, task="regression")
    m = H.regression_metrics(
        p.values.loc[ctx.oos], f.loc[ctx.oos, "y_voladj"], f.loc[ctx.oos, "y_dir"]
    )
    pos = ctx.positions(p.values > 0)
    return {
        "title": "Target: volatility-adjusted 5-day return (regression)",
        "prediction_metrics": m,
        "candidates": [candidate(ctx, "E4c", pos, "E0")],
    }


def exp_e5(ctx: Context) -> dict[str, Any]:
    return {
        "title": "Matrix profile / motif features",
        **model_experiment(ctx, "E5", FEATURE_COLUMNS + MP),
    }


def exp_e6a(ctx: Context) -> dict[str, Any]:
    return {
        "title": "Model: logistic regression",
        **model_experiment(ctx, "E6a", FEATURE_COLUMNS, M.logistic),
    }


def exp_e6b(ctx: Context) -> dict[str, Any]:
    return {
        "title": "Model: random forest",
        **model_experiment(ctx, "E6b", FEATURE_COLUMNS, M.random_forest),
    }


def exp_e6c(ctx: Context) -> dict[str, Any]:
    return {
        "title": "Model: XGBoost tuned by inner time-series CV",
        **model_experiment(ctx, "E6c", FEATURE_COLUMNS, lambda: M.TunedXGB(gap=HORIZON)),
    }


def exp_e6d(ctx: Context) -> dict[str, Any]:
    """Diagnostic: are E0's feature importances stable from one year's model to the next?"""
    p = model_predictions(ctx, FEATURE_COLUMNS, "y_dir", M.xgb_classifier)
    imp = pd.DataFrame(p.info["per_fold"]).set_index("test_year")[FEATURE_COLUMNS]
    ranks = imp.rank(axis=1)
    consecutive = [
        float(ranks.iloc[i].corr(ranks.iloc[i + 1], method="spearman"))
        for i in range(len(ranks) - 1)
    ]
    return {
        "title": "Diagnostic: feature importance stability",
        "diagnostics": {
            "mean_importance": imp.mean().sort_values(ascending=False).round(4).to_dict(),
            "rank_corr_consecutive_years_mean": float(np.mean(consecutive)),
            "rank_corr_first_vs_last": float(ranks.iloc[0].corr(ranks.iloc[-1], method="spearman")),
        },
    }


# --------------------------------------------------------------------------- phase B / C

ALL_FEATURES = FEATURE_COLUMNS + VOL + MACRO + CAL + MP


def saved_positions(exp_id: str, strategy: str) -> pd.Series:
    """Target positions of a finished experiment's strategy, from its daily file."""
    d = pd.read_csv(DAILY / f"{exp_id}.csv.gz")
    d = d[d["strategy"] == strategy].drop_duplicates("row").set_index("row")
    return d["target_position"].rename(None)


def _combined(ctx: Context, name: str, label: str) -> dict[str, Any]:
    f = ctx.frame
    p = model_predictions(ctx, ALL_FEATURES, label, lambda: M.TunedXGB(gap=HORIZON))
    m = H.classification_metrics(p.values.loc[ctx.oos], f.loc[ctx.oos, label], p.folds, f)
    pos = ctx.positions(p.values >= 0.5)
    return {
        "features": ALL_FEATURES,
        "prediction_metrics": m,
        "candidates": [candidate(ctx, name, pos, c, m["roc_auc"]) for c in ("BH", "E0")],
        "fold_info": p.info,
    }


def exp_b1(ctx: Context) -> dict[str, Any]:
    return {
        "title": "Combination: all promising features + tuned XGBoost",
        **_combined(ctx, "B1", "y_dir"),
    }


def exp_b2(ctx: Context) -> dict[str, Any]:
    return {
        "title": "Combination B1 with the triple-barrier target",
        **_combined(ctx, "B2", "y_tb"),
    }


def exp_b3(ctx: Context) -> dict[str, Any]:
    pos = saved_positions("B1", "B1") * ctx.frame.loc[ctx.oos, "vt_weight"]
    if "BH_vt" not in ctx._bench:
        ctx._bench["BH_vt"] = ctx.returns(ctx.positions(ctx.frame["vt_weight"]))
    return {
        "title": "Combination B1 sized by volatility targeting",
        "candidates": [candidate(ctx, "B3", pos, "BH"), candidate(ctx, "B3", pos, "BH_vt")],
    }


ROBUSTNESS = [
    ("E6a", "E6a"),
    ("E6b", "E6b"),
    ("E6c", "E6c"),
    ("B1", "B1"),
    ("B2", "B2"),
    ("B3", "B3"),
    ("E1b", "BH_voltarget"),
    ("E1b", "TR_voltarget"),
    ("BENCH", "TR"),
]


def exp_c(ctx: Context) -> dict[str, Any]:
    """Robustness vs buy-and-hold: full period, two sub-periods, doubled costs."""
    years = pd.DatetimeIndex(ctx.frame.loc[ctx.oos, "time"]).tz_convert("America/New_York").year
    first = ctx.oos[np.asarray(years <= 2012)]
    second = ctx.oos[np.asarray(years >= 2013)]
    bh = ctx.bench("BH")
    bh2 = H.returns_from_positions(ctx.frame, ctx.positions(1.0), cost=2 * H.COST)
    rows = []
    for exp_id, strat in ROBUSTNESS:
        pos = saved_positions(exp_id, strat)
        r1 = ctx.returns(pos)
        r2 = H.returns_from_positions(ctx.frame, pos, cost=2 * H.COST)
        full = H.bootstrap_sharpe_diff(r1["return"], bh["return"])
        row = {
            "experiment": exp_id,
            "strategy": strat,
            "full": full,
            "1999_2012": H.bootstrap_sharpe_diff(r1.loc[first, "return"], bh.loc[first, "return"]),
            "2013_2026": H.bootstrap_sharpe_diff(
                r1.loc[second, "return"], bh.loc[second, "return"]
            ),
            "double_cost": H.bootstrap_sharpe_diff(r2["return"], bh2["return"]),
        }
        row["passes"] = bool(
            full["lo"] > 0
            and all(row[k]["point"] > 0 for k in ("1999_2012", "2013_2026", "double_cost"))
        )
        rows.append(row)
    return {"title": "Robustness vs buy-and-hold", "diagnostics": {"vs_BH": rows}}


def exp_d(ctx: Context) -> dict[str, Any]:
    """Phase D: scale exposure by min(1, base rate / P(large drop)) (see PLAN.md)."""
    f = ctx.frame
    p = model_predictions(ctx, FEATURE_COLUMNS, "y_drop", M.xgb_classifier)
    m = H.classification_metrics(p.values.loc[ctx.oos], f.loc[ctx.oos, "y_drop"], p.folds, f)
    year = pd.DatetimeIndex(f.loc[ctx.oos, "time"]).tz_convert("America/New_York").year
    base = pd.Series(p.folds["train_base_rate"].reindex(year).to_numpy(), index=ctx.oos)
    prob = p.values.loc[ctx.oos].clip(lower=1e-6)
    scale = (base / prob).clip(upper=1.0)
    vt, trend = f.loc[ctx.oos, "vt_weight"], f.loc[ctx.oos, "trend"]
    ctx.bench("BH_vt")
    if "TR_vt" not in ctx._bench:
        ctx._bench["TR_vt"] = ctx.returns(ctx.positions(f["trend"] * f["vt_weight"]))
    specs = [
        ("D1", scale, "BH"),
        ("D2", vt * scale, "BH_vt"),
        ("D3", trend * vt * scale, "TR_vt"),
    ]
    years = year
    first, second = ctx.oos[np.asarray(years <= 2012)], ctx.oos[np.asarray(years >= 2013)]
    cands, checks = [], []
    for name, pos, comp in specs:
        pos = ctx.positions(pos)
        comparators = [comp] if comp == "BH" else [comp, "BH"]
        cands.extend(candidate(ctx, name, pos, c, m["roc_auc"]) for c in comparators)
        r1 = ctx.returns(pos)
        r2 = H.returns_from_positions(f, pos, cost=2 * H.COST)
        for cname in comparators:
            c1 = ctx.bench(cname)
            cpos = {
                "BH": ctx.positions(1.0),
                "BH_vt": ctx.positions(f["vt_weight"]),
                "TR_vt": ctx.positions(f["trend"] * f["vt_weight"]),
            }[cname]
            c2 = H.returns_from_positions(f, cpos, cost=2 * H.COST)
            full = H.bootstrap_sharpe_diff(r1["return"], c1["return"])
            row = {
                "strategy": name,
                "comparator": cname,
                "full": full,
                "1999_2012": H.bootstrap_sharpe_diff(
                    r1.loc[first, "return"], c1.loc[first, "return"]
                ),
                "2013_2026": H.bootstrap_sharpe_diff(
                    r1.loc[second, "return"], c1.loc[second, "return"]
                ),
                "double_cost": H.bootstrap_sharpe_diff(r2["return"], c2["return"]),
            }
            row["passes"] = bool(
                full["lo"] > 0
                and all(row[k]["point"] > 0 for k in ("1999_2012", "2013_2026", "double_cost"))
            )
            checks.append(row)
    return {
        "title": "Phase D: large-drop risk overlay (gradual exposure)",
        "prediction_metrics": m,
        "candidates": cands,
        "diagnostics": {
            "robustness": checks,
            "mean_scale": float(scale.mean()),
            "share_days_scaled_down": float((scale < 1).mean()),
            "share_days_below_half": float((scale < 0.5).mean()),
        },
    }


EXPERIMENTS: dict[str, tuple[str, Callable[[Context], dict[str, Any]]]] = {
    "BENCH": ("benchmarks", exp_bench),
    "E0": ("baseline", exp_e0),
    "E1a": ("1 volatility regime", exp_e1a),
    "E1b": ("1 volatility regime", exp_e1b),
    "E1c": ("1 volatility regime", exp_e1c),
    "E2a": ("2 cross-asset / macro", exp_e2a),
    "E2b": ("2 cross-asset / macro", exp_e2b),
    "E3a": ("3 meta-labeling", exp_e3a),
    "E3b": ("3 meta-labeling", exp_e3b),
    "E4a": ("4 alternative targets", exp_e4a),
    "E4b": ("4 alternative targets", exp_e4b),
    "E4c": ("4 alternative targets", exp_e4c),
    "E5": ("5 matrix profile", exp_e5),
    "E6a": ("6 models", exp_e6a),
    "E6b": ("6 models", exp_e6b),
    "E6c": ("6 models", exp_e6c),
    "E6d": ("6 models", exp_e6d),
    "B1": ("B combination", exp_b1),
    "B2": ("B combination", exp_b2),
    "B3": ("B combination", exp_b3),
    "C": ("C robustness", exp_c),
    "D": ("D risk overlay", exp_d),
}


# --------------------------------------------------------------------------- bookkeeping


def git_commit() -> str:
    try:
        sha = subprocess.run(
            ["git", "rev-parse", "--short", "HEAD"],
            capture_output=True,
            text=True,
            cwd=HERE,
            check=True,
        ).stdout.strip()
        dirty = subprocess.run(
            ["git", "status", "--porcelain", "--", "src", "experiments/run.py"],
            capture_output=True,
            text=True,
            cwd=HERE,
        ).stdout.strip()
        return sha + ("-dirty" if dirty else "")
    except Exception:
        return "unknown"


def _clean(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items() if not str(k).startswith("_")}
    if isinstance(obj, list | tuple):
        return [_clean(v) for v in obj]
    if isinstance(obj, np.floating | float):
        return None if not np.isfinite(obj) else float(obj)
    if isinstance(obj, np.integer):
        return int(obj)
    return obj


def save(exp_id: str, group: str, result: dict[str, Any], seconds: float) -> None:
    RESULTS.mkdir(parents=True, exist_ok=True)
    DAILY.mkdir(parents=True, exist_ok=True)
    frames = []
    for c in result.get("candidates", []):
        d = c["_returns"].copy()
        d.insert(0, "strategy", c["name"])
        d.insert(0, "row", d.index)
        frames.append(d)
    if frames:
        daily = pd.concat(frames).drop_duplicates(subset=["strategy", "row"])
        daily.to_csv(DAILY / f"{exp_id}.csv.gz", index=False, float_format="%.8g")
    record = {
        "id": exp_id,
        "group": group,
        **result,
        "protocol": {
            "first_test_year": H.FIRST_TEST_YEAR,
            "embargo": H.EMBARGO,
            "min_train_rows": H.MIN_TRAIN_ROWS,
            "cost": H.COST,
            "execution": H.EXECUTION,
            "bootstrap": [H.BOOT_BLOCK, H.BOOT_SAMPLES, H.BOOT_SEED, H.CI_LEVEL],
        },
        "data_hashes": file_hashes(),
        "git_commit": git_commit(),
        "finished": datetime.now().isoformat(timespec="seconds"),
        "runtime_seconds": round(seconds, 1),
    }
    record.pop("fold_info", None)
    (RESULTS / f"{exp_id}.json").write_text(json.dumps(_clean(record), indent=2), encoding="utf-8")


def load_results() -> dict[str, dict[str, Any]]:
    return {
        p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(RESULTS.glob("*.json"))
    }


def write_leaderboard() -> None:
    res = load_results()
    lines = [
        "# Leaderboard",
        "",
        "Generated by `experiments/run.py` from `experiments/results/*.json`. Walk-forward "
        "1999-2026, next-open fills, 0.11% cost per unit of position change. ΔSharpe is "
        "versus the comparator, with a 90% block-bootstrap interval. Rules: "
        "experiments/PLAN.md.",
        "",
        "| ID | Strategy | vs | Sharpe | ΔSharpe [90% CI] | CAGR | Max DD | Calmar "
        "| Exposure | AUC | Verdict |",
        "|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    order = list(EXPERIMENTS)
    for exp_id in sorted(res, key=lambda k: order.index(k) if k in order else 99):
        r = res[exp_id]
        auc = (r.get("prediction_metrics") or {}).get("roc_auc")
        for c in r.get("candidates", []):
            p, d = c["performance"], c["sharpe_diff"]
            lines.append(
                f"| {exp_id} | {c['name']} | {c['comparator']} | {p['sharpe']:.2f} "
                f"| {d['point']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}] | {p['cagr'] * 100:.1f}% "
                f"| {p['max_drawdown'] * 100:.1f}% | {p['calmar']:.2f} "
                f"| {p.get('exposure', 1) * 100:.0f}% "
                f"| {'' if auc is None else f'{auc:.3f}'} | **{c['verdict']}** |"
            )
        if not r.get("candidates"):
            lines.append(f"| {exp_id} | (diagnostic) | | | | | | | | | see JSON |")
    (HERE / "LEADERBOARD.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def log(line: str) -> None:
    with open(HERE / "LOG.md", "a", encoding="utf-8") as f:
        f.write(f"- {datetime.now().isoformat(timespec='minutes')} {line}\n")


def summary_line(exp_id: str, result: dict[str, Any]) -> str:
    parts = []
    for c in result.get("candidates", []):
        d = c["sharpe_diff"]
        parts.append(
            f"{c['name']} vs {c['comparator']}: Sharpe {c['performance']['sharpe']:.2f}"
            f" ({d['point']:+.2f} [{d['lo']:+.2f}, {d['hi']:+.2f}]) "
            f"-> {c['verdict']}"
        )
    auc = (result.get("prediction_metrics") or {}).get("roc_auc")
    if auc is not None:
        parts.append(f"AUC {auc:.3f}")
    return f"**{exp_id}** done: " + ("; ".join(parts) if parts else "diagnostic saved")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--only", help="comma-separated experiment IDs")
    ap.add_argument("--force", action="store_true", help="re-run even if a result exists")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args(argv)

    done = set(load_results())
    if args.list:
        for k, (group, _) in EXPERIMENTS.items():
            print(f"{k:6s} {'done' if k in done else 'todo':5s} {group}")
        return 0
    ids = list(EXPERIMENTS) if args.all else [s.strip() for s in (args.only or "").split(",") if s]
    if not ids:
        ap.error("use --all, --only or --list")
    todo = [i for i in ids if args.force or i not in done]
    if not todo:
        print("Nothing to do: all selected experiments have results.")
        return 0
    ctx = Context()
    print(f"Frame: {len(ctx.frame)} rows, out-of-sample rows: {len(ctx.oos)}")
    failed = 0
    for exp_id in todo:
        group, fn = EXPERIMENTS[exp_id]
        t0 = time.time()
        print(f"== {exp_id} ({group}) ...", flush=True)
        try:
            result = fn(ctx)
        except Exception:
            failed += 1
            log(f"**{exp_id}** FAILED: {traceback.format_exc().splitlines()[-1]}")
            traceback.print_exc()
            continue
        save(exp_id, group, result, time.time() - t0)
        if exp_id == "E0":  # reuse E0's returns as a comparator without refitting
            ctx._bench["E0"] = result["candidates"][0]["_returns"]
        write_leaderboard()
        line = summary_line(exp_id, result)
        log(line)
        print(line, flush=True)
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
