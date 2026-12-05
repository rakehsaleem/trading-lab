"""
Walk-forward evaluation: retrain every year, test on the following year.

A single train/test split gives one number from one market regime. Walk-forward
gives one out-of-sample result per year::

    fold 1: train [start ........ 1999] | embargo | test 2000
    fold 2: train [start ............ 2000] | embargo | test 2001
    ...
    fold N: train [start ........................ 2025] | embargo | test 2026

The training window expands (all history before the test year). The last
``embargo`` rows before each test year are dropped from training because their
labels look into the test year. Every test row is predicted by a model that
never saw it, so stitching the test years together gives one continuous
out-of-sample record that can be backtested like a live track record.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, brier_score_loss, roc_auc_score

from .backtest import TRADING_DAYS_PER_YEAR, performance, strategy_returns
from .baselines import always_long, trend_signal
from .features import FEATURE_COLUMNS
from .model import make_model


@dataclass(frozen=True)
class Fold:
    """Row positions (iloc) of one walk-forward fold."""

    test_year: int
    train_rows: np.ndarray
    test_rows: np.ndarray


def yearly_folds(
    times: pd.Series, embargo: int, min_train_rows: int, first_test_year: int | None = None
) -> list[Fold]:
    """
    Expanding-window folds with one calendar year per test set.

    Args:
        times: Bar timestamps, oldest first (the dataset's ``time`` column).
        embargo: Rows removed from the end of each training window (use the horizon).
        min_train_rows: Skip test years with fewer training rows than this.
        first_test_year: Optional earliest test year.

    Returns:
        Folds in chronological order. Every training row comes before every test row.
    """
    years = pd.DatetimeIndex(times).tz_convert("America/New_York").year
    folds = []
    for year in sorted(set(years)):
        if first_test_year is not None and year < first_test_year:
            continue
        test_rows = np.flatnonzero(years == year)
        train_end = max(int(test_rows[0]) - embargo, 0)
        if train_end < min_train_rows:
            continue
        folds.append(Fold(int(year), np.arange(train_end), test_rows))
    return folds


def calibration_table(prob: pd.Series, outcome: pd.Series, bins: int = 10) -> pd.DataFrame:
    """
    Compare predicted probabilities with what actually happened.

    Rows are grouped into ``bins`` equal-count buckets by predicted probability.
    A calibrated model has ``observed_up_rate`` close to ``mean_predicted`` in
    every bucket.
    """
    df = pd.DataFrame({"prob": prob.to_numpy(), "outcome": outcome.to_numpy()})
    df["bucket"] = pd.qcut(df["prob"], q=bins, duplicates="drop")
    table = df.groupby("bucket", observed=True).agg(
        rows=("outcome", "size"),
        mean_predicted=("prob", "mean"),
        observed_up_rate=("outcome", "mean"),
    )
    return table.reset_index(drop=True)


@dataclass
class WalkForwardResult:
    folds: pd.DataFrame  # one row per test year
    daily: pd.DataFrame  # one row per out-of-sample bar: prices, probabilities, signals, returns
    strategies: pd.DataFrame  # one row per strategy: performance over all test years
    calibration: pd.DataFrame
    summary: dict[str, Any] = field(default_factory=dict)


def walk_forward(
    dataset: pd.DataFrame,
    horizon_days: int,
    model_params: dict[str, Any],
    cost_per_change: float,
    execution: str = "next_open",
    min_train_rows: int = 5 * TRADING_DAYS_PER_YEAR,
    first_test_year: int | None = None,
    trend_window: int = 200,
) -> WalkForwardResult:
    """
    Run the walk-forward evaluation and compare the model with baselines.

    Strategies, all simulated with the same execution and costs:

    - ``model``: long when the model's P(up) >= 0.5
    - ``trend_sma{window}``: long when close > its ``trend_window``-bar average
    - ``buy_hold``: always long

    Args:
        dataset: Output of ``features.build_dataset`` (needs time, open, close,
            features and target).
        horizon_days: Target horizon; also the embargo.
        model_params: Keyword arguments for ``model.make_model``.
        cost_per_change: Commission + slippage per position change.
        execution: ``"next_open"`` or ``"close"`` (see ``backtest``).
        min_train_rows: Minimum training rows for the first fold (default ~5 years).
        first_test_year: Optional earliest test year.
        trend_window: Moving-average window of the trend baseline.

    Raises:
        ValueError: If the data is too short to form any fold.
    """
    ds = dataset.reset_index(drop=True)
    folds = yearly_folds(ds["time"], horizon_days, min_train_rows, first_test_year)
    if not folds:
        raise ValueError(
            f"No walk-forward folds: need more than {min_train_rows} training rows "
            "before a test year"
        )

    trend = trend_signal(ds["close"], trend_window)
    prob = pd.Series(np.nan, index=ds.index)
    fold_rows = []
    for fold in folds:
        train, test = ds.iloc[fold.train_rows], ds.iloc[fold.test_rows]
        model = make_model(**model_params)
        model.fit(train[FEATURE_COLUMNS], train["target"].astype(int))
        p = model.predict_proba(test[FEATURE_COLUMNS])[:, 1]
        prob.iloc[fold.test_rows] = p

        y = test["target"].astype(int)
        base_rate = float(train["target"].mean())  # what the training data alone would predict
        fold_rows.append(
            {
                "test_year": fold.test_year,
                "train_rows": len(train),
                "test_rows": len(test),
                "accuracy": accuracy_score(y, (p >= 0.5).astype(int)),
                "always_up_accuracy": float(y.mean()),
                "roc_auc": roc_auc_score(y, p) if y.nunique() > 1 else np.nan,
                "brier": brier_score_loss(y, p),
                "brier_base_rate": brier_score_loss(y, np.full(len(y), base_rate)),
                "share_predicted_up": float((p >= 0.5).mean()),
            }
        )

    oos = np.concatenate([f.test_rows for f in folds])
    daily = ds.loc[oos, ["time", "open", "close", "target"]].copy()
    daily["prob_up"] = prob.loc[oos]
    signals = {
        "model": (daily["prob_up"] >= 0.5).astype(int),
        f"trend_sma{trend_window}": trend.loc[oos],
        "buy_hold": always_long(daily.index),
    }

    strategy_rows = []
    for name, signal in signals.items():
        r = strategy_returns(daily["close"], signal, cost_per_change, daily["open"], execution)
        daily[f"signal_{name}"] = signal
        daily[f"return_{name}"] = r["return"]
        strategy_rows.append({"strategy": name, **performance(r["return"], r["position"])})
    strategies = pd.DataFrame(strategy_rows).set_index("strategy")

    # Calendar-year net returns of each strategy, added to the fold table
    year = pd.DatetimeIndex(daily["time"]).tz_convert("America/New_York").year
    folds_df = pd.DataFrame(fold_rows).set_index("test_year")
    for name in signals:
        yearly = (1 + daily[f"return_{name}"]).groupby(year).prod() - 1
        folds_df[f"return_{name}"] = yearly

    diff = folds_df["accuracy"] - folds_df["always_up_accuracy"]
    brier = brier_score_loss(daily["target"].astype(int), daily["prob_up"])
    brier_ref = float(
        (folds_df["brier_base_rate"] * folds_df["test_rows"]).sum() / folds_df["test_rows"].sum()
    )
    summary = {
        "folds": len(folds_df),
        "test_period": [str(daily["time"].iloc[0]), str(daily["time"].iloc[-1])],
        "execution": execution,
        "cost_per_change": cost_per_change,
        "accuracy": float(accuracy_score(daily["target"], signals["model"])),
        "always_up_accuracy": float(daily["target"].mean()),
        "roc_auc": float(roc_auc_score(daily["target"], daily["prob_up"])),
        "folds_beating_always_up": int((diff > 0).sum()),
        "mean_accuracy_edge": float(diff.mean()),
        "accuracy_edge_std_error": float(diff.std(ddof=1) / np.sqrt(len(diff)))
        if len(diff) > 1
        else float("nan"),
        "brier": float(brier),
        "brier_base_rate": brier_ref,
        "brier_skill": float(1 - brier / brier_ref) if brier_ref > 0 else float("nan"),
    }
    return WalkForwardResult(
        folds=folds_df,
        daily=daily.reset_index(drop=True),
        strategies=strategies,
        calibration=calibration_table(daily["prob_up"], daily["target"]),
        summary=summary,
    )
