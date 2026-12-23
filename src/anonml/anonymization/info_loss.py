"""How much information microaggregation destroys, and checks on the groups.

Main measure (Domingo-Ferrer and Mateo-Sanz, 2002; verify before citing):

    SSE = sum over records and QIs of (z_original - z_anonymized)^2
    SST = sum over records and QIs of (z_original - column mean)^2
    IL  = 100 * SSE / SST      (in %)

z are the QIs scaled with the mean and std of the ORIGINAL train split.
SST is the SSE we would get if every record were replaced by the global mean
(one single group), so IL = 0 % means no change and IL = 100 % means as bad as
releasing only the averages.

Also: mean absolute error per QI in real units, group sizes, the k-anonymity
check, how many categorical QIs changed, and how homogeneous the sensitive
attribute is inside each group (k-anonymity does not protect the diagnosis if a
whole group has the same one).
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from anonml.anonymization.base import fit_scaler, scale
from anonml.eda.privacy import class_sizes


def scaled_pair(original: pd.DataFrame, anonymized: pd.DataFrame, qi: list[str]):
    """Scale original and anonymized QIs with the mean/std of the ORIGINAL data."""
    X = original[qi].to_numpy(dtype=float)
    Y = anonymized[qi].to_numpy(dtype=float)
    mean, std = fit_scaler(X)
    return scale(X, mean, std), scale(Y, mean, std)


def sse(Z_original: np.ndarray, Z_anonymized: np.ndarray) -> float:
    """Sum of squared differences between original and anonymized (scaled) values."""
    return float(np.sum((Z_original - Z_anonymized) ** 2))


def sst(Z_original: np.ndarray) -> float:
    """Total sum of squares: squared differences to the column means."""
    return float(np.sum((Z_original - Z_original.mean(axis=0)) ** 2))


def il_ratio(Z_original: np.ndarray, Z_anonymized: np.ndarray) -> float:
    """Information loss in %: 100 * SSE / SST."""
    return 100 * sse(Z_original, Z_anonymized) / sst(Z_original)


def mae_per_column(original: pd.DataFrame, anonymized: pd.DataFrame, columns: list[str]) -> dict:
    """Mean absolute change of every column, in its real units (years, mm Hg...)."""
    return {col: float((original[col] - anonymized[col]).abs().mean()) for col in columns}


def changed_records(original: pd.DataFrame, anonymized: pd.DataFrame, columns: list[str]) -> dict:
    """How many records changed value in each column (used for sex and fbs)."""
    return {col: int((original[col] != anonymized[col]).sum()) for col in columns}


def group_size_stats(labels: np.ndarray) -> dict:
    """Number of groups and their smallest, mean and largest size."""
    _, sizes = np.unique(labels, return_counts=True)
    return {
        "n_groups": len(sizes),
        "smallest_group": int(sizes.min()),
        "mean_group_size": float(sizes.mean()),
        "largest_group": int(sizes.max()),
    }


def k_anonymity(anonymized: pd.DataFrame, qi: list[str]) -> int:
    """Observed k: size of the smallest set of records with identical QI values.

    Computed on the released table, not on the labels: two groups that happen to
    get the same values form one bigger class, which is fine.
    """
    return int(class_sizes(anonymized, qi).min())


def sensitive_homogeneity(df: pd.DataFrame, labels: np.ndarray, sensitive: str) -> dict:
    """How much the groups reveal about the sensitive attribute.

    pct_groups_homogeneous: % of groups where every record has the same value
        (an attacker who finds the group learns the value for sure).
    min_distinct: smallest number of different values inside a group
        (the observed l of l-diversity; we report it, we do not enforce it).
    mean_majority_share: average share of the most frequent value per group.
    """
    groups = df[sensitive].groupby(np.asarray(labels))
    distinct = groups.nunique()
    majority = groups.agg(lambda s: s.value_counts(normalize=True).iloc[0])
    return {
        "pct_groups_homogeneous": float(100 * (distinct == 1).mean()),
        "min_distinct": int(distinct.min()),
        "mean_majority_share": float(majority.mean()),
    }


def summarize(
    original: pd.DataFrame,
    anonymized: pd.DataFrame,
    labels: np.ndarray,
    qi: list[str],
    categorical_qi: list[str],
    sensitive: str,
) -> dict:
    """All the metrics of one anonymization run, as one flat dictionary (one table row)."""
    Z_orig, Z_anon = scaled_pair(original, anonymized, qi)
    row = {
        "sse": sse(Z_orig, Z_anon),
        "sst": sst(Z_orig),
        "il_ratio": il_ratio(Z_orig, Z_anon),
        "observed_k": k_anonymity(anonymized, qi),
        **group_size_stats(labels),
    }
    row.update({f"mae_{c}": v for c, v in mae_per_column(original, anonymized, qi).items()})
    row.update({f"changed_{c}": v for c, v in changed_records(original, anonymized, categorical_qi).items()})
    row.update({f"{sensitive}_{m}": v for m, v in sensitive_homogeneity(original, labels, sensitive).items()})
    return row
