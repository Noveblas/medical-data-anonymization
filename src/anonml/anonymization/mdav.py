"""MDAV (Maximum Distance to Average Vector): the non-ML baseline of microaggregation.

MDAV builds groups of k records directly, without any clustering model, by always
starting from the records at the edge of the data (the hardest ones to group):

    while at least 3k records are unassigned:
        c = centroid (mean) of the unassigned records
        r = unassigned record farthest from c
        group 1 = r and its k-1 nearest unassigned records
        s = unassigned record farthest from r
        group 2 = s and its k-1 nearest unassigned records
    if 2k to 3k-1 records are left:
        one group = record farthest from their centroid and its k-1 nearest;
        the k to 2k-1 records left form the last group
    else (k to 2k-1 records left):
        they all form the last group

Every group has between k and 2k-1 records by construction, so no repair step
(base.enforce_min_group_size) is needed, unlike K-means.

Ties (equal distances) are broken by the lowest row position, so the result is
fully deterministic: MDAV has no randomness and needs no seed.

Reference: Domingo-Ferrer and Torra (2005), "Ordinal, continuous and heterogeneous
k-anonymity through microaggregation", Data Mining and Knowledge Discovery.
(Verify before citing.)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from anonml.anonymization.base import aggregate, fit_scaler, scale, split_qi


def farthest(Z: np.ndarray, candidates: np.ndarray, point: np.ndarray) -> int:
    """Row of `candidates` farthest from `point` (Euclidean distance).

    `candidates` is kept sorted, and np.argmax returns the first maximum,
    so a tie goes to the lowest row position.
    """
    d2 = np.sum((Z[candidates] - point) ** 2, axis=1)   # squared distance: same order
    return int(candidates[np.argmax(d2)])


def group_around(Z: np.ndarray, candidates: np.ndarray, center: int, k: int) -> np.ndarray:
    """`center` plus its k-1 nearest rows among `candidates`.

    The center is added explicitly instead of taking "the k nearest": if another
    record is identical to it (distance 0 too), the center must still be in its group.
    A stable sort keeps equal distances in row order (tie -> lowest row position).
    """
    others = candidates[candidates != center]
    d2 = np.sum((Z[others] - Z[center]) ** 2, axis=1)
    nearest = others[np.argsort(d2, kind="stable")[: k - 1]]
    return np.concatenate(([center], nearest))


def mdav_groups(Z: np.ndarray, k: int) -> np.ndarray:
    """Group label of every row of Z (already scaled), with MDAV.

    Labels are 0, 1, 2, ... in the order the groups are formed.
    """
    n = len(Z)
    if n < k:
        raise ValueError(f"Cannot build groups of {k} records from only {n} records")
    labels = np.full(n, -1)
    remaining = np.arange(n)                  # unassigned rows, always in ascending order
    next_label = 0

    def assign(rows: np.ndarray) -> np.ndarray:
        """Give `rows` the next label and return the rows that are still unassigned."""
        nonlocal next_label
        labels[rows] = next_label
        next_label += 1
        return remaining[~np.isin(remaining, rows)]

    # Step 1: two groups per round, from opposite edges of the remaining data.
    while len(remaining) >= 3 * k:
        centroid = Z[remaining].mean(axis=0)
        r = farthest(Z, remaining, centroid)
        remaining = assign(group_around(Z, remaining, r, k))
        s = farthest(Z, remaining, Z[r])      # r is already assigned; distances are to it
        remaining = assign(group_around(Z, remaining, s, k))

    # Step 2: between 2k and 3k-1 left -> one more group of k.
    if len(remaining) >= 2 * k:
        centroid = Z[remaining].mean(axis=0)
        r = farthest(Z, remaining, centroid)
        remaining = assign(group_around(Z, remaining, r, k))

    # Step 3: the k to 2k-1 records left form the last group.
    if len(remaining) > 0:
        assign(remaining)
    return labels


def mdav_microaggregation(
    df: pd.DataFrame,
    qi: list[str],
    categorical: list[str],
    k: int,
) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """Anonymize `df` with MDAV so that every record shares its QI values with >= k-1 others.

    Same inputs and outputs as kmeans_microaggregation (without the K-means parameters):
    returns (anonymized df, group label of every record, details of the run).
    """
    numeric_qi, categorical_qi = split_qi(qi, categorical)

    # 1. Scale the QIs exactly as for K-means, so both methods see the same distances.
    X = df[qi].to_numpy(dtype=float)
    mean, std = fit_scaler(X)
    Z = scale(X, mean, std)

    # 2. MDAV groups (sizes k..2k-1, no repair needed).
    labels = mdav_groups(Z, k)

    # 3. Replace the QIs by the group mean / mode (in real units), as for K-means.
    anonymized = aggregate(df, labels, numeric_qi, categorical_qi)

    details = {"n_groups_final": int(labels.max()) + 1}
    return anonymized, labels, details
