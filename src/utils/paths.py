"""
Path resolution utilities for the Trading Lab project.

This module provides functions to reliably find project root and resolve
paths to data and model directories, regardless of where code is executed.
"""

from pathlib import Path
from typing import Optional


def get_project_root(start_path: Optional[Path] = None) -> Path:
    """
    Find the project root directory.

    The root is the first directory (starting at ``start_path`` and walking up)
    that contains ``src/utils``. With no ``start_path``, the root is derived
    from this file's own location, so the answer does not depend on the
    current working directory (notebooks run from their own folder).

    Note: an earlier version accepted any folder containing ``models/`` or
    ``src/``, which matched ``src/`` itself (it contains ``src/models/``) and
    caused data to be written under ``src/.../data``.

    Args:
        start_path: Optional directory to start searching from.

    Returns:
        Absolute path to the project root.
    """
    if start_path is None:
        # src/utils/paths.py -> parents[0]=utils, [1]=src, [2]=project root
        return Path(__file__).resolve().parents[2]

    start_path = Path(start_path).resolve()
    for candidate in [start_path, *start_path.parents]:
        if (candidate / "src" / "utils").is_dir():
            return candidate
    raise FileNotFoundError(f"No project root (containing src/utils) above {start_path}")


def resolve_data_path(relative_path: str, data_type: str = "processed") -> Path:
    """
    Resolve a data file path relative to project root.
    
    Args:
        relative_path: Relative path to data file (e.g., "spy_featured.csv")
        data_type: Type of data directory ("raw" or "processed", default: "processed")
    
    Returns:
        Resolved absolute Path to the data file
    
    Example:
        >>> resolve_data_path("spy_featured.csv", "processed")
        Path('/path/to/project/data/processed/spy_featured.csv')
    """
    project_root = get_project_root()
    data_dir = project_root / "data" / data_type
    return (data_dir / relative_path).resolve()


def resolve_model_path(model_filename: str) -> Path:
    """
    Resolve a model file path relative to project root.
    
    Args:
        model_filename: Name of model file (e.g., "xgboost_spy_v1.pkl")
    
    Returns:
        Resolved absolute Path to the model file
    
    Example:
        >>> resolve_model_path("xgboost_spy_v1.pkl")
        Path('/path/to/project/models/xgboost_spy_v1.pkl')
    """
    project_root = get_project_root()
    models_dir = project_root / "models"
    return (models_dir / model_filename).resolve()


def find_data_file(pattern: str, data_type: str = "raw") -> Optional[Path]:
    """
    Find a data file matching a pattern in the data directory.
    
    Args:
        pattern: File pattern to search for (e.g., "SPY*.csv")
        data_type: Type of data directory ("raw" or "processed", default: "raw")
    
    Returns:
        Path to the newest matching file (by name; fetched files carry a
        YYYYMMDD_HHMMSS timestamp), or None if not found
    
    Example:
        >>> find_data_file("SPY*.csv", "raw")
        Path('/path/to/project/data/raw/SPY_D1_20251228_215819.csv')
    """
    project_root = get_project_root()
    data_dir = project_root / "data" / data_type
    
    if not data_dir.exists():
        return None
    
    matches = sorted(data_dir.glob(pattern))
    return matches[-1] if matches else None

