"""Project-root detection must not depend on the working directory."""

import os
from pathlib import Path

from src.utils.paths import find_data_file, get_project_root

ROOT = Path(__file__).resolve().parents[1]


def test_root_from_any_cwd(tmp_path: Path) -> None:
    old = os.getcwd()
    try:
        for cwd in [ROOT / "src" / "features", ROOT / "src", tmp_path]:
            os.chdir(cwd)
            assert get_project_root() == ROOT
    finally:
        os.chdir(old)


def test_root_search_from_nested_dir() -> None:
    # src/ contains src/models/, which the old heuristic mistook for the root
    assert get_project_root(ROOT / "src" / "features") == ROOT


def test_find_data_file_returns_newest(tmp_path: Path, monkeypatch) -> None:
    raw = tmp_path / "data" / "raw"
    raw.mkdir(parents=True)
    for name in ["SPY_D1_20250101_000000.csv", "SPY_D1_20261205_010102.csv", "SPY_D1_20260114_202244.csv"]:
        (raw / name).write_text("x")
    monkeypatch.setattr("src.utils.paths.get_project_root", lambda start_path=None: tmp_path)
    assert find_data_file("SPY*.csv", "raw").name == "SPY_D1_20261205_010102.csv"
