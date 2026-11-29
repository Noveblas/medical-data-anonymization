"""Privacy analysis BEFORE anonymization (re-identification risk of the raw data).

Idea: an attacker who knows the quasi-identifiers (QI) of a person looks for
records with exactly those values. All records that share the same QI values
form an *equivalence class*.
  - class of size 1  -> the record is unique: the attacker finds the person.
  - smallest class   -> the k of k-anonymity that the data already satisfies.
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
    """Main risk numbers for one set of quasi-identifiers.

    pct_below_k: % of records in classes smaller than k, i.e. the records that
    break k-anonymity and that anonymization will have to protect.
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
    """Risk when the attacker knows the first 1, 2, ..., n quasi-identifiers.

    Shows how fast records become unique as more attributes are known.
    The order is the one in the config.
    """
    return pd.DataFrame([privacy_summary(df, qi[:i], k_values) for i in range(1, len(qi) + 1)])


def class_size_distribution(df: pd.DataFrame, qi: list[str]) -> pd.DataFrame:
    """How many classes (and records) have size 1, 2, 3, ..."""
    sizes = class_sizes(df, qi)
    table = sizes.value_counts().sort_index().rename_axis("class_size").reset_index(name="n_classes")
    table["n_records"] = table["class_size"] * table["n_classes"]
    table["pct_records"] = (100 * table["n_records"] / len(df)).round(2)
    return table
