"""Project-root detection and configuration loading."""

import os
from pathlib import Path

import pytest

from trading_lab.config import Settings, load_config
from trading_lab.paths import find_latest_file, get_project_root

REPO = Path(__file__).resolve().parents[1]


def test_root_from_any_cwd_inside_repo(monkeypatch) -> None:
    monkeypatch.delenv("TRADING_LAB_ROOT", raising=False)
    old = os.getcwd()
    try:
        # src/ contains folders that an older heuristic mistook for the root
        for cwd in [REPO, REPO / "src", REPO / "src" / "trading_lab", REPO / "notebooks"]:
            os.chdir(cwd)
            assert get_project_root() == REPO
    finally:
        os.chdir(old)


def test_root_env_var_wins(project_root: Path) -> None:
    assert get_project_root() == project_root


def test_find_latest_file_returns_newest(tmp_path: Path) -> None:
    for name in [
        "SPY_D1_20250101_000000.csv",
        "SPY_D1_20261205_010102.csv",
        "SPY_D1_20260114_202244.csv",
    ]:
        (tmp_path / name).write_text("x")
    assert find_latest_file(tmp_path, "SPY*.csv").name == "SPY_D1_20261205_010102.csv"
    assert find_latest_file(tmp_path / "missing", "*.csv") is None


def test_config_partial_file_merges_over_defaults(project_root: Path) -> None:
    (project_root / "config" / "config.yaml").write_text("features:\n  horizon_days: 3\n")
    s = Settings(load_config())
    assert s.horizon == 3
    assert s.symbol == "SPY"
    assert s.cost == pytest.approx(0.0011)


def test_repo_example_config_matches_defaults(monkeypatch) -> None:
    monkeypatch.setenv("TRADING_LAB_ROOT", str(REPO))
    s = Settings.load(REPO / "config" / "config.example.yaml")
    assert (s.symbol, s.horizon, s.train_ratio, s.n_estimators) == ("SPY", 5, 0.8, 100)


def test_explicit_missing_config_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "nope.yaml")
