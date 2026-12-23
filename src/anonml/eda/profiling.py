"""Descriptive tables of the dataset: profile, distributions, outliers, correlations.

These functions only describe the data; they do not change it.
"""
from __future__ import annotations

import pandas as pd

from anonml.config import binary_target


def column_profile(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """One row per column with its role, missing values and basic statistics."""
    target = cfg["target"]
    target_bin = binary_target(cfg)  # equal to target if the target is already binary
    rows = []
    for col in df.columns:
        values = df[col]
        if col in (target, target_bin):
            kind = "target"
        elif col in cfg["numeric"]:
            kind = "numeric"
        elif col in cfg["categorical"]:
            kind = "categorical"
        else:
            kind = "other"
        rows.append({
            "column": col,
            "type": kind,
            "quasi_identifier": col in cfg["quasi_identifiers"],
            "sensitive": col in cfg["sensitive"],
            "n_missing": int(values.isna().sum()),
            "pct_missing": round(100 * values.isna().mean(), 2),
            "n_unique": int(values.nunique()),
            "min": values.min(),
            "q1": values.quantile(0.25),
            "median": values.median(),
            "q3": values.quantile(0.75),
            "max": values.max(),
            "mean": round(values.mean(), 3),
            "std": round(values.std(), 3),
        })
    return pd.DataFrame(rows)


def value_counts_table(df: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Counts and percentages of every value of each column (long format).

    Missing values are counted as their own value (NaN).
    """
    parts = []
    for col in columns:
        counts = df[col].value_counts(dropna=False).sort_index()
        parts.append(pd.DataFrame({
            "column": col,
            "value": counts.index,
            "count": counts.values,
            "pct": (100 * counts.values / len(df)).round(2),
        }))
    return pd.concat(parts, ignore_index=True)


def outliers_iqr(df: pd.DataFrame, numeric: list[str], factor: float = 1.5) -> pd.DataFrame:
    """Count outliers per numeric column with the IQR rule (Tukey's fences).

    A value is an outlier if it is below Q1 - factor*IQR or above Q3 + factor*IQR.
    """
    rows = []
    for col in numeric:
        lower, upper = _iqr_fences(df[col], factor)
        is_out = (df[col] < lower) | (df[col] > upper)
        rows.append({
            "column": col,
            "lower_fence": round(lower, 2),
            "upper_fence": round(upper, 2),
            "n_outliers": int(is_out.sum()),
            "pct_outliers": round(100 * is_out.mean(), 2),
        })
    return pd.DataFrame(rows)


def outlier_records(df: pd.DataFrame, numeric: list[str], factor: float = 1.5) -> pd.DataFrame:
    """List every outlier value with its row, for qualitative inspection."""
    parts = []
    for col in numeric:
        lower, upper = _iqr_fences(df[col], factor)
        out = df.loc[(df[col] < lower) | (df[col] > upper), [col]]
        parts.append(pd.DataFrame({
            "row_id": out.index,
            "column": col,
            "value": out[col].values,
            "side": ["low" if v < lower else "high" for v in out[col]],
        }))
    return pd.concat(parts, ignore_index=True).sort_values(["column", "value"])


def _iqr_fences(values: pd.Series, factor: float) -> tuple[float, float]:
    q1, q3 = values.quantile(0.25), values.quantile(0.75)
    iqr = q3 - q1
    return q1 - factor * iqr, q3 + factor * iqr


def correlation_columns(df: pd.DataFrame, cfg: dict) -> list[str]:
    """Columns where a correlation coefficient makes sense.

    Numeric columns, binary categoricals (0/1) and the target(s). Nominal
    categoricals with more than two codes (e.g. chest pain type 1-4) are left
    out: their codes are labels, not quantities. They are analysed with
    target_rate_by_category instead.
    """
    binary = [c for c in cfg["categorical"] if df[c].nunique() == 2]
    targets = [cfg["target"]]
    target_bin = binary_target(cfg)
    # Add the binary target only if it is a different column (not for Ulianova 'cardio').
    if target_bin != cfg["target"] and target_bin in df.columns:
        targets.append(target_bin)
    return list(cfg["numeric"]) + binary + targets


def correlation_matrix(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Spearman correlation (rank based: robust to outliers and fine for ordinal codes).

    Missing values are ignored pair by pair.
    """
    return df[correlation_columns(df, cfg)].corr(method="spearman").round(3)


def target_rate_by_category(df: pd.DataFrame, categorical: list[str], target_bin: str) -> pd.DataFrame:
    """For each value of each categorical column: number of records and % with target_bin = 1."""
    parts = []
    for col in categorical:
        grouped = df.groupby(col, dropna=False)[target_bin].agg(["count", "mean"]).reset_index()
        parts.append(pd.DataFrame({
            "column": col,
            "value": grouped[col],
            "count": grouped["count"],
            f"pct_{target_bin}_1": (100 * grouped["mean"]).round(1),
        }))
    return pd.concat(parts, ignore_index=True)
