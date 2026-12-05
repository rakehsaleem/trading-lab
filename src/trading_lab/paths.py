"""
Project path resolution.

All data and model files live under the project root:

    <root>/data/raw/        fetched OHLCV CSVs (timestamped)
    <root>/data/processed/  feature datasets
    <root>/models/          trained models + metadata
    <root>/config/          config.yaml (optional) and config.example.yaml
"""

from __future__ import annotations

import os
from pathlib import Path

ROOT_ENV_VAR = "TRADING_LAB_ROOT"


def _is_root(path: Path) -> bool:
    return (path / "pyproject.toml").is_file() and (path / "src" / "trading_lab").is_dir()


def get_project_root(start_path: Path | None = None) -> Path:
    """
    Find the project root.

    Resolution order:
    1. The ``TRADING_LAB_ROOT`` environment variable, if set (used by tests and
       to point the CLI at another data/model directory).
    2. The first directory at or above ``start_path`` (default: the current
       working directory) that contains ``pyproject.toml`` and ``src/trading_lab``.
    3. The same search starting from this file's location (editable installs).
    4. The current working directory.
    """
    env = os.environ.get(ROOT_ENV_VAR)
    if env:
        return Path(env).resolve()

    starts = [Path(start_path) if start_path else Path.cwd(), Path(__file__).resolve().parent]
    for start in starts:
        start = start.resolve()
        for candidate in [start, *start.parents]:
            if _is_root(candidate):
                return candidate
    return Path.cwd().resolve()


def data_dir(kind: str) -> Path:
    """Return ``<root>/data/<kind>`` where kind is ``raw`` or ``processed``."""
    if kind not in {"raw", "processed"}:
        raise ValueError("kind must be 'raw' or 'processed'")
    return get_project_root() / "data" / kind


def models_dir() -> Path:
    """Return ``<root>/models``."""
    return get_project_root() / "models"


def find_latest_file(directory: Path, pattern: str) -> Path | None:
    """
    Return the newest file in ``directory`` matching ``pattern``, or None.

    Newest is decided by file name: fetched files carry a ``YYYYMMDD_HHMMSS``
    timestamp, so lexical order is chronological order.
    """
    if not directory.exists():
        return None
    matches = sorted(directory.glob(pattern))
    return matches[-1] if matches else None
