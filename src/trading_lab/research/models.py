"""
Model factories for the study (E0, E4c, E6a-c).
"""

from __future__ import annotations

import itertools
from typing import Any

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import log_loss
from sklearn.model_selection import TimeSeriesSplit
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def xgb_classifier(
    max_depth: int = 3, n_estimators: int = 100, learning_rate: float = 0.05, random_state: int = 42
) -> Any:
    import xgboost as xgb

    return xgb.XGBClassifier(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        random_state=random_state,
        eval_metric="logloss",
    )


def xgb_regressor(
    max_depth: int = 3, n_estimators: int = 100, learning_rate: float = 0.05, random_state: int = 42
) -> Any:
    import xgboost as xgb

    return xgb.XGBRegressor(
        n_estimators=n_estimators,
        learning_rate=learning_rate,
        max_depth=max_depth,
        random_state=random_state,
    )


def logistic() -> Any:
    """L2 logistic regression; imputation and scaling are fitted on training rows only."""
    return make_pipeline(
        SimpleImputer(strategy="median"), StandardScaler(), LogisticRegression(C=1.0, max_iter=2000)
    )


def random_forest() -> Any:
    return make_pipeline(
        SimpleImputer(strategy="median"),
        RandomForestClassifier(
            n_estimators=300, max_depth=4, min_samples_leaf=50, n_jobs=-1, random_state=0
        ),
    )


class TunedXGB:
    """
    XGBoost whose hyper-parameters are chosen inside the training window only (E6c).

    Grid: depth {2,3,4} x trees {100,300} x learning rate {0.03,0.1}. Each candidate is
    scored by mean log-loss over a 3-split time-series CV with a gap of ``gap`` rows
    (the label horizon), then the best is refitted on the whole training window.
    """

    GRID = {"max_depth": [2, 3, 4], "n_estimators": [100, 300], "learning_rate": [0.03, 0.1]}

    def __init__(self, gap: int = 5) -> None:
        self.gap = gap
        self.model_: Any = None
        self.chosen_params_: dict[str, Any] = {}

    def fit(self, X: pd.DataFrame, y: pd.Series) -> TunedXGB:
        cv = TimeSeriesSplit(n_splits=3, gap=self.gap)
        best, best_loss = None, np.inf
        for values in itertools.product(*self.GRID.values()):
            params = dict(zip(self.GRID, values, strict=True))
            losses = []
            for tr, va in cv.split(X):
                m = xgb_classifier(**params).fit(X.iloc[tr], y.iloc[tr])
                losses.append(
                    log_loss(y.iloc[va], m.predict_proba(X.iloc[va])[:, 1], labels=[0, 1])
                )
            if np.mean(losses) < best_loss:
                best, best_loss = params, float(np.mean(losses))
        self.chosen_params_ = {**best, "inner_cv_logloss": best_loss}
        self.model_ = xgb_classifier(**best).fit(X, y)
        return self

    def predict_proba(self, X: pd.DataFrame) -> np.ndarray:
        return self.model_.predict_proba(X)
