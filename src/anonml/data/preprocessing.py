"""Cleaning and missing-value imputation.

Order used by the pipeline (to avoid leakage):
    clean(full data) -> split -> fit_imputer(train only) -> apply_imputer(each split)

`clean` does not learn anything from the data: it only applies fixed rules
written in the config (drop columns/duplicates, unit conversions, fixed valid
ranges, fixed comparisons) and adds the binary target. A row is kept or dropped
by looking at that row alone, so it is safe to apply it before splitting.
"""
from __future__ import annotations

import operator

import numpy as np
import pandas as pd

# Comparison operators allowed in the `drop_if` rules of the config.
DROP_IF_OPS = {
    ">": operator.gt,
    ">=": operator.ge,
    "<": operator.lt,
    "<=": operator.le,
    "==": operator.eq,
    "!=": operator.ne,
}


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


def add_derived(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Add (or replace) the columns listed under `derived` in the config.

    Each rule is {new_column: {from: source, divide_by: number, floor: true/false}}.
    Example (Ulianova): age: {from: age, divide_by: 365.25, floor: true}
    turns the age in days into whole years. If the new name already exists,
    the column is replaced. With floor: true the result is an integer column
    (int64) when it has no missing values.
    """
    derived = cfg.get("derived") or {}
    if not derived:
        return df
    df = df.copy()
    for new_col, rule in derived.items():
        values = df[rule["from"]]
        if "divide_by" in rule:
            values = values / rule["divide_by"]
        if rule.get("floor", False):
            values = np.floor(values)
            if values.notna().all():
                values = values.astype("int64")  # e.g. 50.0 years -> 50
        df[new_col] = values
    return df


def clean_with_report(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, list[dict]]:
    """Rule-based cleaning that does not depend on statistics of the data.

    Steps, in this order (each one is skipped if its config key is missing):
    1. Drop the direct identifiers listed in `drop_identifiers`.
    2. Drop exact duplicated rows (on the raw values).
    3. Add or replace the `derived` columns (e.g. age in days -> years).
    4. Drop rows with a value outside `valid_ranges` ([low, high], inclusive).
    5. Drop rows where a `drop_if` comparison is true (e.g. ap_lo > ap_hi).
    6. Add the binary target.
    Missing values are NOT filled here (that needs train statistics), and a
    missing value never makes a range or drop_if rule drop the row.
    The original row index is kept (it becomes row_id in the processed files).

    Returns the clean data and a report: one dict per step with how many rows
    it removed. The rules are applied one after another, so each count only
    includes rows that were still there after the previous rules.
    """
    report = [{"step": "raw", "rule": "rows read from the raw file",
               "rows_removed": 0, "rows_after": len(df)}]

    def log_step(step: str, rule: str, before: int) -> None:
        report.append({"step": step, "rule": rule,
                       "rows_removed": before - len(df), "rows_after": len(df)})

    # 1. Identifiers: removes columns, not rows.
    identifiers = cfg.get("drop_identifiers") or []
    df = df.drop(columns=identifiers)
    log_step("drop_identifiers", "columns: " + (", ".join(identifiers) or "none"), len(df))

    # 2. Exact duplicates.
    before = len(df)
    df = df.drop_duplicates()
    log_step("duplicates", "exact duplicated rows", before)

    # 3. Derived columns (no rows removed).
    for new_col, rule in (cfg.get("derived") or {}).items():
        text = rule["from"]
        if "divide_by" in rule:
            text = f"{text} / {rule['divide_by']}"
        if rule.get("floor", False):
            text = f"floor({text})"
        log_step("derived", f"{new_col} = {text}", len(df))
    df = add_derived(df, cfg)

    # 4. Valid ranges: keep low <= value <= high (or missing).
    for col, (low, high) in (cfg.get("valid_ranges") or {}).items():
        before = len(df)
        keep = df[col].between(low, high) | df[col].isna()
        df = df[keep]
        log_step("valid_range", f"{col} in [{low}, {high}]", before)

    # 5. drop_if rules: [left column, operator, right column or number].
    for left, op, right in cfg.get("drop_if") or []:
        before = len(df)
        right_values = df[right] if isinstance(right, str) else right
        # A comparison with a missing value is False, so the row is kept.
        drop = DROP_IF_OPS[op](df[left], right_values)
        df = df[~drop]
        log_step("drop_if", f"{left} {op} {right}", before)

    # 6. Binary target (no rows removed).
    df = binarize_target(df, cfg)
    return df, report


def clean(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Same as clean_with_report, but only returns the clean data."""
    df, _ = clean_with_report(df, cfg)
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
