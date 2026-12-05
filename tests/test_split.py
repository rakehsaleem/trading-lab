"""Checks for the chronological split with embargo."""

import pandas as pd
import pytest

from trading_lab.split import chronological_split


def test_split_is_ordered_and_embargoed() -> None:
    df = pd.DataFrame({"i": range(100)})
    train, test = chronological_split(df, train_ratio=0.8, embargo=5)
    assert train["i"].tolist() == list(range(75))
    assert test["i"].tolist() == list(range(80, 100))


def test_no_train_label_reaches_into_test() -> None:
    """With embargo = horizon, the last train label's future bar is before the test start."""
    horizon = 5
    df = pd.DataFrame({"i": range(1000)})
    train, test = chronological_split(df, train_ratio=0.8, embargo=horizon)
    assert train["i"].max() + horizon < test["i"].min()


@pytest.mark.parametrize("ratio", [0.0, 1.0, -0.1])
def test_bad_ratio_raises(ratio: float) -> None:
    with pytest.raises(ValueError):
        chronological_split(pd.DataFrame({"i": range(10)}), train_ratio=ratio, embargo=0)
