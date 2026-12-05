"""
Latest-bar prediction using the same feature code as training.
"""

from __future__ import annotations

from typing import Any

import pandas as pd

from .features import FEATURE_COLUMNS, WARMUP_BARS, compute_features


def predict_latest(ohlcv: pd.DataFrame, model: Any) -> dict[str, Any]:
    """
    Probability that the close ``horizon`` bars after the latest bar is higher.

    Features are computed on the full history passed in (not a short tail), so
    EMA-based features match those seen in training.

    Args:
        ohlcv: Completed daily bars, oldest first (drop any partial bar first).
        model: A fitted classifier with ``predict_proba``.

    Returns:
        Dict with ``time``, ``close``, ``prob_up``, ``direction`` and ``features``.

    Raises:
        ValueError: If there is too little history or the latest features have NaN.
    """
    if len(ohlcv) <= WARMUP_BARS:
        raise ValueError(f"Need more than {WARMUP_BARS} bars, got {len(ohlcv)}")
    feats = compute_features(ohlcv)
    row = feats[FEATURE_COLUMNS].iloc[[-1]]
    if row.isna().any(axis=None):
        raise ValueError(f"Latest feature row has NaN values: {row.iloc[0].to_dict()}")
    prob_up = float(model.predict_proba(row)[0, 1])
    return {
        "time": feats["time"].iloc[-1],
        "close": float(feats["close"].iloc[-1]),
        "prob_up": prob_up,
        "direction": "UP" if prob_up >= 0.5 else "DOWN",
        "features": row.iloc[0].to_dict(),
    }
