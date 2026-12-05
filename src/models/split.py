"""
Chronological train/test splitting with an embargo gap.

Used by both the training and the backtest notebooks so they always agree on
which rows are out-of-sample.
"""

from __future__ import annotations

from typing import Tuple

import pandas as pd


def chronological_split(
    df: pd.DataFrame, train_ratio: float, embargo: int
) -> Tuple[pd.DataFrame, pd.DataFrame]:
    """
    Split rows in time order and drop an embargo gap from the end of training.

    The label at row ``i`` uses the close at row ``i + horizon``. Without a gap,
    the last ``horizon`` training labels are computed from prices that fall in
    the test period, which leaks test information into training. Dropping
    ``embargo = horizon`` rows from the end of the training set removes that
    overlap::

        |------ train ------|-- embargo --|------ test ------|
        0          split - embargo      split               n

    Args:
        df: Dataset sorted oldest-first.
        train_ratio: Fraction of rows before the split point (0 < r < 1).
        embargo: Rows removed from the end of the training set (>= 0). Use the
            target horizon.

    Returns:
        ``(train_df, test_df)``; the test set starts exactly at the split point.
    """
    if not 0.0 < train_ratio < 1.0:
        raise ValueError("train_ratio must be between 0 and 1")
    if embargo < 0:
        raise ValueError("embargo must be >= 0")
    split_idx = int(len(df) * train_ratio)
    train_end = max(split_idx - embargo, 0)
    train_df = df.iloc[:train_end].copy()
    test_df = df.iloc[split_idx:].copy().reset_index(drop=True)
    return train_df, test_df
