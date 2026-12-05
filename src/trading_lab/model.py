"""
Model training, evaluation and persistence.

A trained model is stored as two files in ``models/``:

- ``<name>.json`` (XGBoost) or ``<name>.pkl`` (scikit-learn fallback)
- ``<name>.meta.json``: feature list, horizon, train/test periods, metrics

The metadata lets prediction refuse a model trained on different features.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.metrics import accuracy_score, roc_auc_score

from .features import FEATURE_COLUMNS
from .paths import models_dir
from .split import chronological_split


def xgboost_available() -> bool:
    """XGBoost can fail to import on macOS without libomp."""
    try:
        import xgboost  # noqa: F401
    except Exception:
        return False
    return True


def make_model(
    n_estimators: int, learning_rate: float, random_state: int, max_depth: int = 3
) -> Any:
    """
    XGBoost classifier, or scikit-learn GradientBoosting if XGBoost is unavailable.

    ``max_depth`` defaults to 3 (XGBoost's own default is 6): with depth 6 the
    model scored 0.77 accuracy on training data and 0.58 on test data, a sign
    of memorising noise.
    """
    if xgboost_available():
        import xgboost as xgb

        return xgb.XGBClassifier(
            n_estimators=n_estimators,
            learning_rate=learning_rate,
            random_state=random_state,
            max_depth=max_depth,
            eval_metric="logloss",
        )
    from sklearn.ensemble import GradientBoostingClassifier

    return GradientBoostingClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        random_state=random_state,
        max_depth=max_depth,
    )


def evaluate(model: Any, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    """
    Accuracy, ROC AUC and the 'always up' baseline on one dataset.

    ``always_up_accuracy`` is the share of positive labels: the accuracy of a
    model that predicts "up" every time. A useful model must beat it.
    """
    proba = model.predict_proba(X)[:, 1]
    pred = (proba >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y, pred)),
        "always_up_accuracy": float(y.mean()),
        "roc_auc": float(roc_auc_score(y, proba)) if y.nunique() > 1 else float("nan"),
        "rows": int(len(y)),
    }


@dataclass
class TrainResult:
    model: Any
    metadata: dict[str, Any]


def train(
    dataset: pd.DataFrame,
    horizon_days: int,
    train_ratio: float,
    n_estimators: int,
    learning_rate: float,
    random_state: int,
    max_depth: int = 3,
) -> TrainResult:
    """
    Fit on the chronological training split (embargo = horizon) and evaluate both splits.

    Args:
        dataset: Output of ``features.build_dataset`` (has ``time``, features, ``target``).
    """
    train_df, test_df = chronological_split(dataset, train_ratio=train_ratio, embargo=horizon_days)
    if train_df.empty or test_df.empty:
        raise ValueError("Train or test split is empty; need more data")

    model = make_model(n_estimators, learning_rate, random_state, max_depth)
    model.fit(train_df[FEATURE_COLUMNS], train_df["target"].astype(int))

    metadata = {
        "model_type": "xgboost" if xgboost_available() else "sklearn",
        "features": list(FEATURE_COLUMNS),
        "horizon_days": horizon_days,
        "train_ratio": train_ratio,
        "embargo": horizon_days,
        "params": {
            "n_estimators": n_estimators,
            "learning_rate": learning_rate,
            "random_state": random_state,
            "max_depth": max_depth,
        },
        "train_period": [str(train_df["time"].iloc[0]), str(train_df["time"].iloc[-1])],
        "test_period": [str(test_df["time"].iloc[0]), str(test_df["time"].iloc[-1])],
        "metrics": {
            "train": evaluate(model, train_df[FEATURE_COLUMNS], train_df["target"].astype(int)),
            "test": evaluate(model, test_df[FEATURE_COLUMNS], test_df["target"].astype(int)),
        },
    }
    return TrainResult(model=model, metadata=metadata)


def save_model(result: TrainResult, name: str, directory: Path | None = None) -> Path:
    """Save the model and its metadata; returns the model file path."""
    directory = directory or models_dir()
    directory.mkdir(parents=True, exist_ok=True)
    if result.metadata["model_type"] == "xgboost":
        path = directory / f"{name}.json"
        result.model.save_model(str(path))
    else:
        path = directory / f"{name}.pkl"
        joblib.dump(result.model, path)
    meta_path = directory / f"{name}.meta.json"
    meta_path.write_text(json.dumps(result.metadata, indent=2), encoding="utf-8")
    return path


def load_model(name: str, directory: Path | None = None) -> tuple[Any, dict[str, Any]]:
    """
    Load a model saved by ``save_model``.

    Raises:
        FileNotFoundError: If the model or metadata file is missing.
        ValueError: If the model's features differ from the current ``FEATURE_COLUMNS``.
    """
    directory = directory or models_dir()
    meta_path = directory / f"{name}.meta.json"
    if not meta_path.exists():
        raise FileNotFoundError(f"{meta_path} not found. Run `trading-lab train` first.")
    metadata = json.loads(meta_path.read_text(encoding="utf-8"))
    if metadata["features"] != FEATURE_COLUMNS:
        raise ValueError(
            "Model was trained on different features; retrain it.\n"
            f"  model:   {metadata['features']}\n  current: {FEATURE_COLUMNS}"
        )
    if metadata["model_type"] == "xgboost":
        import xgboost as xgb

        model = xgb.XGBClassifier()
        model.load_model(str(directory / f"{name}.json"))
    else:
        model = joblib.load(directory / f"{name}.pkl")
    return model, metadata
