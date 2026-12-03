"""Save/load helpers. Every function creates the parent folder if needed."""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd


def ensure_dir(path: str | Path) -> Path:
    """Create a folder (and its parents) if it does not exist and return it."""
    path = Path(path)
    path.mkdir(parents=True, exist_ok=True)
    return path


def save_table(df: pd.DataFrame, path: str | Path, index: bool = False) -> Path:
    """Save a DataFrame as CSV."""
    path = Path(path)
    ensure_dir(path.parent)
    df.to_csv(path, index=index)
    return path


def save_json(obj: dict, path: str | Path) -> Path:
    """Save a dictionary as indented JSON (NumPy numbers are converted to Python ones)."""
    path = Path(path)
    ensure_dir(path.parent)
    with open(path, "w", encoding="utf-8") as f:
        json.dump(obj, f, indent=2, default=_to_builtin)
    return path


def load_json(path: str | Path) -> dict:
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def save_figure(fig, path: str | Path, dpi: int = 150) -> Path:
    """Save a matplotlib figure as PNG."""
    path = Path(path)
    ensure_dir(path.parent)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
    return path


def _to_builtin(value):
    """Help json.dump with NumPy types (np.int64, np.float64...)."""
    if hasattr(value, "item"):
        return value.item()
    raise TypeError(f"Cannot save {type(value)} as JSON")
