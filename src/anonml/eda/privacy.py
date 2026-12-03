"""Descriptive privacy analysis before anonymization.

An equivalence class groups records with the same quasi-identifier (QI) values.
A class of size 1 is distinguishable within the table given exact QI values;
this alone does not establish a real person's identity. The smallest class
size gives the observed k for the chosen QIs. No attack is run here.
"""
from __future__ import annotations

import pandas as pd


def class_sizes(df: pd.DataFrame, qi: list[str]) -> pd.Series:
    """Size of every equivalence class (one value per class). Missing values form their own group."""
    return df.groupby(qi, dropna=False).size()


def record_class_size(df: pd.DataFrame, qi: list[str]) -> pd.Series:
    """For every record, the size of the class it belongs to (same index as df)."""
    return df.groupby(qi, dropna=False)[qi[0]].transform("size")


def privacy_summary(df: pd.DataFrame, qi: list[str], k_values: list[int]) -> dict:
    """Class sizes and record percentages for one set of quasi-identifiers.

    pct_below_k: percentage of records in classes smaller than k.
    These thresholds are nested: the same record can count toward several.
    """
    sizes = class_sizes(df, qi)
    per_record = record_class_size(df, qi)
    summary = {
        "quasi_identifiers": "+".join(qi),
        "n_qi": len(qi),
        "n_records": len(df),
        "n_classes": len(sizes),
        "min_k": int(sizes.min()),
        "median_class_size": float(sizes.median()),
        "pct_unique": round(100 * (per_record == 1).mean(), 2),
    }
    for k in k_values:
        summary[f"pct_below_k{k}"] = round(100 * (per_record < k).mean(), 2)
    return summary


def privacy_by_qi_prefix(df: pd.DataFrame, qi: list[str], k_values: list[int]) -> pd.DataFrame:
    """Summarize class sizes as QIs are added cumulatively in config order."""
    return pd.DataFrame([privacy_summary(df, qi[:i], k_values) for i in range(1, len(qi) + 1)])


def class_size_distribution(df: pd.DataFrame, qi: list[str]) -> pd.DataFrame:
    """How many classes (and records) have size 1, 2, 3, ..."""
    sizes = class_sizes(df, qi)
    table = sizes.value_counts().sort_index().rename_axis("class_size").reset_index(name="n_classes")
    table["n_records"] = table["class_size"] * table["n_classes"]
    table["pct_records"] = (100 * table["n_records"] / len(df)).round(2)
    return table
