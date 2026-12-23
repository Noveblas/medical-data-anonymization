"""Load the raw dataset and check that it is the expected file.

The raw file is only read, never modified (CLAUDE.md: data/raw/ is read-only).
"""
from __future__ import annotations

import hashlib
from pathlib import Path

import pandas as pd

from anonml.config import resolve_path


def file_sha256(path: str | Path) -> str:
    """SHA-256 fingerprint of a file. Same bytes -> same fingerprint."""
    sha = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            sha.update(block)
    return sha.hexdigest()


def load_raw(cfg: dict) -> pd.DataFrame:
    """Read the raw file described in the data config into a DataFrame.

    Column names, separator and missing-value markers all come from the config.
    header: null -> no header row, names taken from `columns` (e.g. Cleveland);
    header: 0 -> names read from the first line of the file (e.g. Ulianova, sep ";").
    In both cases validate_raw checks that the names equal `columns`.
    """
    path = resolve_path(cfg["raw_file"])
    if not path.exists():
        raise FileNotFoundError(
            f"Raw data not found at {path}. See data/README.md to download it."
        )
    header = cfg.get("header")  # None -> the file has no header row
    df = pd.read_csv(
        path,
        header=header,
        names=cfg["columns"] if header is None else None,
        sep=cfg.get("separator", ","),
        na_values=cfg.get("na_values"),
    )
    return df


def validate_raw(df: pd.DataFrame, cfg: dict) -> dict:
    """Check the loaded data against the config and return a small report.

    Checks: file fingerprint, number of rows and columns, column names, that
    every column is numeric, and that coded columns only use allowed codes.
    Raises ValueError at the first failed check.
    """
    expected = cfg.get("expected") or {}
    path = resolve_path(cfg["raw_file"])
    report = {"file": str(cfg["raw_file"]), "rows": len(df), "columns": df.shape[1]}

    # 1. Same file as documented in data/README.md?
    sha = file_sha256(path)
    report["sha256"] = sha
    if expected.get("sha256") and sha != expected["sha256"]:
        raise ValueError(f"SHA-256 mismatch: got {sha}, expected {expected['sha256']}")

    # 2. Shape and column names.
    if expected.get("rows") is not None and len(df) != expected["rows"]:
        raise ValueError(f"Expected {expected['rows']} rows, got {len(df)}")
    if expected.get("columns") is not None and df.shape[1] != expected["columns"]:
        raise ValueError(f"Expected {expected['columns']} columns, got {df.shape[1]}")
    if list(df.columns) != list(cfg["columns"]):
        raise ValueError(f"Column names differ from config: {list(df.columns)}")

    # 3. Everything should be numeric after reading (a stray text value would
    #    turn the whole column into text).
    not_numeric = [c for c in df.columns if not pd.api.types.is_numeric_dtype(df[c])]
    if not_numeric:
        raise ValueError(f"Non-numeric columns (unexpected text values?): {not_numeric}")

    # 4. Coded columns only contain the documented codes.
    for col, allowed in (cfg.get("allowed_values") or {}).items():
        values = set(df[col].dropna().unique())
        bad = values - set(allowed)
        if bad:
            raise ValueError(f"Column '{col}' has values outside {allowed}: {sorted(bad)}")

    report["missing_per_column"] = {c: int(n) for c, n in df.isna().sum().items() if n > 0}
    report["rows_with_missing"] = int(df.isna().any(axis=1).sum())
    report["duplicated_rows"] = int(df.duplicated().sum())
    return report
