"""Building blocks shared by every microaggregation method (K-means, later MDAV).

Microaggregation in three steps:

    1. Put the quasi-identifiers (QIs) on a common scale, so that no column
       dominates the distance only because of its units (chol ~ 200, sex = 0/1).
    2. Split the records into groups of AT LEAST k similar records
       (this is the only step that changes between methods).
    3. Replace the QIs of every record by a summary of its group: the mean for
       numeric QIs, the mode for categorical QIs (the mean of 0/1 is not a valid code).

After step 3 every record shares its QI values with at least k-1 others:
the table is k-anonymous with respect to the QIs.

Only the QIs are changed. row_id, the sensitive attribute and the other columns
are copied as they are.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# --- Step 1: scaling -----------------------------------------------------------

def fit_scaler(X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Learn the mean and standard deviation of every column (z-score scaling).

    Same formula as sklearn's StandardScaler (population std, ddof=0).
    A constant column has std 0; we use 1 instead to avoid dividing by zero
    (the scaled column is then all zeros, which is harmless).
    """
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std = np.where(std > 0, std, 1.0)
    return mean, std


def scale(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    """z = (x - mean) / std, column by column."""
    return (X - mean) / std


# --- Step 2 (common part): minimum group size ----------------------------------

def group_centroids(X: np.ndarray, labels: np.ndarray) -> dict[int, np.ndarray]:
    """Mean point of every group, as {label: centroid}."""
    return {int(g): X[labels == g].mean(axis=0) for g in np.unique(labels)}


def enforce_min_group_size(X: np.ndarray, labels: np.ndarray, k: int) -> np.ndarray:
    """Merge groups with fewer than k records into the nearest group.

    K-means does not guarantee a minimum group size, but k-anonymity needs one.
    Repeat until every group has >= k records:
      - take the smallest group (ties: the lowest label, so the result is reproducible);
      - find the group whose centroid is closest to its centroid (Euclidean distance
        in the scaled space);
      - give all its records the label of that group.
    Merging two small groups can still give a group < k; the loop handles it.

    X must be the SCALED data used for clustering. Returns new labels, numbered 0..G-1.
    """
    if len(X) < k:
        raise ValueError(f"Cannot build groups of {k} records from only {len(X)} records")
    labels = np.asarray(labels).copy()
    while True:
        groups, sizes = np.unique(labels, return_counts=True)
        if sizes.min() >= k or len(groups) == 1:
            break
        small = groups[np.argmin(sizes)]                # np.argmin returns the first minimum
        centroids = group_centroids(X, labels)
        others = [g for g in groups if g != small]
        dists = [np.sum((centroids[g] - centroids[small]) ** 2) for g in others]
        nearest = others[int(np.argmin(dists))]
        labels[labels == small] = nearest
    return relabel_consecutive(labels)


def relabel_consecutive(labels: np.ndarray) -> np.ndarray:
    """Rename the group labels to 0, 1, 2, ... keeping their relative order."""
    _, new_labels = np.unique(labels, return_inverse=True)
    return new_labels


# --- Step 3: aggregation -------------------------------------------------------

def aggregate(
    df: pd.DataFrame,
    labels: np.ndarray,
    numeric_qi: list[str],
    categorical_qi: list[str],
) -> pd.DataFrame:
    """Replace the QIs of every record by its group mean (numeric) or mode (categorical).

    Values stay in real units (years, mm Hg, mg/dl) and are NOT rounded, so all
    records in a group get exactly the same values.
    If a categorical QI has a tie inside a group (e.g. 2 men and 2 women), the
    smallest code is chosen, so the result is reproducible.
    Every other column (row_id, num, ...) is copied unchanged, in the same order.
    """
    out = df.copy()
    groups = pd.Series(np.asarray(labels), index=df.index)
    for col in numeric_qi:
        out[col] = df[col].groupby(groups).transform("mean")
    for col in categorical_qi:
        # Series.mode() returns the most frequent values sorted ascending: take the first.
        out[col] = df[col].groupby(groups).transform(lambda s: s.mode().iloc[0])
    return out


def split_qi(qi: list[str], categorical: list[str]) -> tuple[list[str], list[str]]:
    """Split the QIs into (numeric, categorical) using the column types of the data config."""
    numeric_qi = [c for c in qi if c not in categorical]
    categorical_qi = [c for c in qi if c in categorical]
    return numeric_qi, categorical_qi
