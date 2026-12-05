"""
Shared evaluation harness for the improvement study.

Every experiment goes through the same steps, so results are comparable:

1. ``walk_forward_predict``: yearly expanding walk-forward, embargo, out-of-sample predictions.
2. A strategy turns predictions (or rules) into target positions between 0 and 1.
3. ``returns_from_positions``: next-open execution with costs (``backtest.strategy_returns``).
4. ``compare``: Sharpe difference vs a comparator with a block-bootstrap interval, and a verdict
   using the rule written in experiments/PLAN.md before any result was seen.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import brier_score_loss, roc_auc_score

from ..backtest import performance, strategy_returns
from ..evaluation import yearly_folds

FIRST_TEST_YEAR = 1999
MIN_TRAIN_ROWS = 5 * 252
EMBARGO = 5
COST = 0.0011
EXECUTION = "next_open"
BOOT_BLOCK = 20
BOOT_SAMPLES = 2000
BOOT_SEED = 0
CI_LEVEL = 0.90


@dataclass
class Predictions:
    """Out-of-sample predictions for the test rows (index = frame index)."""

    values: pd.Series
    folds: pd.DataFrame  # one row per test year
    info: dict[str, Any] = field(default_factory=dict)


def walk_forward_predict(
    frame: pd.DataFrame,
    features: list[str],
    label: str,
    model_factory: Callable[[], Any],
    task: str = "classification",
    train_mask: pd.Series | None = None,
    first_test_year: int = FIRST_TEST_YEAR,
    min_train_rows: int = MIN_TRAIN_ROWS,
    embargo: int = EMBARGO,
) -> Predictions:
    """
    Fit one model per test year on all earlier rows (minus the embargo) and predict the year.

    Training rows are further limited to rows with a known label and, if given, where
    ``train_mask`` is True (used for meta-labeling). Every test row gets a prediction.

    Returns P(label = 1) for classification, the predicted value for regression.
    """
    folds = yearly_folds(frame["time"], embargo, min_train_rows, first_test_year)
    if not folds:
        raise ValueError("No walk-forward folds")
    preds = pd.Series(np.nan, index=frame.index)
    rows, extra = [], []
    for fold in folds:
        train = frame.iloc[fold.train_rows]
        keep = train[label].notna()
        if train_mask is not None:
            keep &= train_mask.iloc[fold.train_rows].astype(bool)
        train = train[keep]
        test = frame.iloc[fold.test_rows]
        model = model_factory()
        y = train[label].astype(int) if task == "classification" else train[label]
        model.fit(train[features], y)
        if task == "classification":
            p = model.predict_proba(test[features])[:, 1]
        else:
            p = model.predict(test[features])
        preds.iloc[fold.test_rows] = p
        rows.append(
            {
                "test_year": fold.test_year,
                "train_rows": len(train),
                "test_rows": len(test),
                "train_base_rate": float(y.mean()),
            }
        )
        if hasattr(model, "chosen_params_"):
            extra.append({"test_year": fold.test_year, **model.chosen_params_})
        if hasattr(model, "feature_importances_"):
            extra.append(
                {
                    "test_year": fold.test_year,
                    **dict(zip(features, map(float, model.feature_importances_), strict=True)),
                }
            )
    info = {"per_fold": extra} if extra else {}
    return Predictions(preds, pd.DataFrame(rows).set_index("test_year"), info)


def oos_index(frame: pd.DataFrame, first_test_year: int = FIRST_TEST_YEAR) -> pd.Index:
    """Index of all rows in the test years (first_test_year .. end)."""
    years = pd.DatetimeIndex(frame["time"]).tz_convert("America/New_York").year
    return frame.index[years >= first_test_year]


def returns_from_positions(
    frame: pd.DataFrame, positions: pd.Series, cost: float = COST, execution: str = EXECUTION
) -> pd.DataFrame:
    """Net daily returns of target ``positions`` (0..1) on the rows of ``positions.index``."""
    sub = frame.loc[positions.index]
    r = strategy_returns(sub["close"], positions.clip(0, 1), cost, sub["open"], execution)
    return pd.DataFrame(
        {
            "time": sub["time"],
            "target_position": positions,
            "position": r["position"],
            "return": r["return"],
        }
    )


def classification_metrics(
    prob: pd.Series, label: pd.Series, folds: pd.DataFrame, frame: pd.DataFrame
) -> dict[str, Any]:
    """AUC, accuracy vs majority class, Brier skill vs each fold's training base rate."""
    ok = label.notna() & prob.notna()
    p, y = prob[ok], label[ok].astype(int)
    years = pd.DatetimeIndex(frame.loc[p.index, "time"]).tz_convert("America/New_York").year
    base = pd.Series(folds["train_base_rate"].reindex(years).to_numpy(), index=p.index)
    majority = max(y.mean(), 1 - y.mean())
    pred = (p >= 0.5).astype(int)
    per_year = pd.DataFrame({"y": y, "pred": pred, "year": years})
    acc_y = per_year.groupby("year").apply(
        lambda g: (g["y"] == g["pred"]).mean(), include_groups=False
    )
    maj_y = per_year.groupby("year")["y"].apply(lambda s: max(s.mean(), 1 - s.mean()))
    brier = brier_score_loss(y, p)
    brier_ref = brier_score_loss(y, base.clip(0, 1))
    return {
        "rows": int(len(y)),
        "positive_rate": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, p)) if y.nunique() > 1 else float("nan"),
        "accuracy": float((pred == y).mean()),
        "majority_accuracy": float(majority),
        "years_beating_majority": int((acc_y > maj_y).sum()),
        "years": int(len(acc_y)),
        "brier": float(brier),
        "brier_ref": float(brier_ref),
        "brier_skill": float(1 - brier / brier_ref) if brier_ref > 0 else float("nan"),
    }


def regression_metrics(pred: pd.Series, target: pd.Series, direction: pd.Series) -> dict:
    """Rank information coefficient and sign hit rate."""
    ok = pred.notna() & target.notna()
    ic = pred[ok].rank().corr(target[ok].rank())
    hit = ((pred[ok] > 0).astype(int) == direction[ok].astype(int)).mean()
    return {
        "rows": int(ok.sum()),
        "rank_ic": float(ic),
        "sign_hit_rate": float(hit),
        "positive_rate": float(direction[ok].mean()),
    }


def _sharpe(r: np.ndarray) -> np.ndarray:
    sd = r.std(axis=-1, ddof=1)
    return np.where(sd > 1e-12, r.mean(axis=-1) / np.where(sd > 0, sd, 1) * np.sqrt(252), 0.0)


def bootstrap_sharpe_diff(
    a: pd.Series,
    b: pd.Series,
    block: int = BOOT_BLOCK,
    samples: int = BOOT_SAMPLES,
    seed: int = BOOT_SEED,
    level: float = CI_LEVEL,
) -> dict[str, float]:
    """
    Sharpe(a) - Sharpe(b) with a stationary block-bootstrap interval.

    Days are resampled in blocks of random length (mean ``block``) so that volatility
    clustering is preserved; the same resampled days are used for both series.
    """
    x = pd.concat([a, b], axis=1).dropna().to_numpy().T
    n = x.shape[1]
    rng = np.random.default_rng(seed)
    diffs = []
    for start in range(0, samples, 250):  # chunks keep memory small
        k = min(250, samples - start)
        idx = np.empty((k, n), dtype=np.int64)
        idx[:, 0] = rng.integers(0, n, k)
        for t in range(1, n):
            restart = rng.random(k) < 1.0 / block
            idx[:, t] = np.where(restart, rng.integers(0, n, k), (idx[:, t - 1] + 1) % n)
        diffs.append(_sharpe(x[0][idx]) - _sharpe(x[1][idx]))
    diffs = np.concatenate(diffs)
    lo, hi = np.quantile(diffs, [(1 - level) / 2, 1 - (1 - level) / 2])
    point = float(_sharpe(x[0][None, :])[0] - _sharpe(x[1][None, :])[0])
    return {"point": point, "lo": float(lo), "hi": float(hi)}


def verdict(
    diff: dict[str, float], mdd: float, comparator_mdd: float, auc: float | None = None
) -> str:
    """The pre-registered rule from experiments/PLAN.md."""
    if diff["lo"] > 0:
        return "helpful"
    support = mdd > comparator_mdd or (auc is not None and auc > 0.52)
    if diff["point"] > 0 and support:
        return "promising"
    return "not helpful"


def evaluate_candidate(
    returns: pd.DataFrame, comparator: pd.DataFrame, auc: float | None = None
) -> dict[str, Any]:
    """Performance, Sharpe difference interval and verdict for one strategy vs its comparator."""
    perf = performance(returns["return"], returns["position"])
    comp = performance(comparator["return"], comparator["position"])
    diff = bootstrap_sharpe_diff(returns["return"], comparator["return"])
    return {
        "performance": perf,
        "comparator_performance": comp,
        "sharpe_diff": diff,
        "verdict": verdict(diff, perf["max_drawdown"], comp["max_drawdown"], auc),
    }


def yearly_returns(returns: pd.DataFrame) -> pd.Series:
    year = pd.DatetimeIndex(returns["time"]).tz_convert("America/New_York").year
    return (1 + returns["return"]).groupby(year.to_numpy()).prod() - 1
