"""Cleaning and missing-value imputation.

Order used by the pipeline (to avoid leakage):
    clean(full data) -> split -> fit_imputer(train only) -> apply_imputer(each split)

`clean` does not learn anything from the data (it only drops columns/duplicates
and adds the binary target), so it is safe to apply it before splitting.
"""
from __future__ import annotations

import pandas as pd


def binarize_target(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Add the binary target: 1 if target > threshold, else 0 (original column kept)."""
    opts = cfg.get("binarize_target") or {}
    if not opts.get("enabled", False):
        return df
    target = cfg["target"]
    missing_count = df[target].isna().sum()
    if missing_count:
        raise ValueError(f"Target '{target}' has {missing_count} missing values; cannot binarize it.")
    df = df.copy()
    df[opts["new_name"]] = (df[target] > opts["threshold"]).astype(int)
    return df


def clean(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Rule-based cleaning that does not depend on statistics of the data.

    1. Drop direct identifiers listed in the config.
    2. Drop exact duplicated rows.
    3. Add the binary target.
    Missing values are NOT filled here (that needs train statistics).
    """
    df = df.drop(columns=cfg.get("drop_identifiers") or [])
    df = df.drop_duplicates()
    df = binarize_target(df, cfg)
    return df


def fit_imputer(train: pd.DataFrame, cfg: dict) -> dict:
    """Learn the fill value of each column with missing values, from TRAIN only.

    Returns {column: fill value}. Columns with strategy 'drop' are not included
    (their incomplete rows are removed in apply_imputer instead).
    """
    fill_values = {}
    for col, strategy in (cfg.get("missing_strategy") or {}).items():
        if strategy == "mode":
            # mode() can return several values when there is a tie: take the smallest.
            fill_values[col] = train[col].mode(dropna=True).sort_values().iloc[0]
        elif strategy == "median":
            fill_values[col] = train[col].median()
        elif strategy == "mean":
            fill_values[col] = train[col].mean()
    # Convert NumPy numbers to plain Python numbers (easier to save as JSON).
    return {col: (v.item() if hasattr(v, "item") else v) for col, v in fill_values.items()}


def apply_imputer(
    df: pd.DataFrame, fill_values: dict, cfg: dict, int_columns: list[str] | None = None
) -> pd.DataFrame:
    """Fill missing values with the learned values and drop rows marked 'drop'.

    By default, there is no integer conversion. If `int_columns` is supplied,
    convert those columns to int64 only when all filled values fit exactly.
    Raises ValueError if a column still has missing values but no strategy.
    """
    df = df.fillna(value=fill_values)
    drop_cols = [c for c, s in (cfg.get("missing_strategy") or {}).items() if s == "drop"]
    if drop_cols:
        df = df.dropna(subset=drop_cols)
    still_missing = [c for c in df.columns if df[c].isna().any()]
    if still_missing:
        raise ValueError(f"Missing values without a strategy in config: {still_missing}")
    for col in int_columns or []:
        values = df[col]
        # A value must be both integral and representable as a signed 64-bit integer.
        if (values % 1 == 0).all() and values.between(-(2**63), 2**63, inclusive="left").all():
            df[col] = values.astype("int64")
    return df


def whole_number_columns(df: pd.DataFrame) -> list[str]:
    """Float columns whose (non-missing) values are all whole numbers, e.g. age 63.0.

    This only identifies candidates: imputation may introduce a fraction.
    apply_imputer checks that the actual conversion is lossless.
    """
    cols = []
    for col in df.columns:
        values = df[col].dropna()
        if pd.api.types.is_float_dtype(values) and (values == values.round()).all():
            cols.append(col)
    return cols
