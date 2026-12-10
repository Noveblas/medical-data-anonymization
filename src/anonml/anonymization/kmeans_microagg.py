"""K-means microaggregation, written from scratch with NumPy (no sklearn.cluster).

K-means looks for G centroids c_1..c_G that minimise the within-group sum of squares

    inertia = sum over records x of  min_g ||x - c_g||^2

Lloyd's algorithm alternates two steps until no record changes group:
    (a) assignment: every record goes to its nearest centroid;
    (b) update: every centroid moves to the mean of its records.
Each step can only lower the inertia, so the algorithm always stops, but maybe in
a local minimum. That is why the starting centroids matter (k-means++) and why we
run it n_init times with different seeds and keep the best run.

For microaggregation we want groups of about k records, so G = n // k.
K-means does not enforce a minimum size, so afterwards groups with fewer than k
records are merged with their nearest group (base.enforce_min_group_size).

Reference for k-means++: Arthur and Vassilvitskii (2007), "k-means++: the
advantages of careful seeding", Proc. SODA. (Verify before citing.)
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from anonml.anonymization.base import (
    aggregate,
    enforce_min_group_size,
    fit_scaler,
    scale,
    split_qi,
)

# --- Distances -----------------------------------------------------------------

def nearest_centroid(
    X: np.ndarray, centroids: np.ndarray, block_size: int = 2048
) -> tuple[np.ndarray, np.ndarray]:
    """For every record: index of the nearest centroid and squared distance to it.

    Uses ||x - c||^2 = ||x||^2 - 2 x.c + ||c||^2, which turns the work into one
    matrix product. Records are processed in blocks of `block_size` rows, so we
    never hold the full (n x G) distance matrix in memory (with n = 49,000 and
    G = 16,000 it would need about 6 GB).
    """
    n = len(X)
    labels = np.empty(n, dtype=np.int64)
    min_d2 = np.empty(n)
    c_sq = np.sum(centroids**2, axis=1)                       # ||c||^2, shape (G,)
    for start in range(0, n, block_size):
        block = X[start:start + block_size]
        d2 = np.sum(block**2, axis=1)[:, None] - 2 * block @ centroids.T + c_sq[None, :]
        np.maximum(d2, 0, out=d2)                             # rounding can give -1e-16
        labels[start:start + block_size] = np.argmin(d2, axis=1)
        min_d2[start:start + block_size] = d2[np.arange(len(block)), labels[start:start + block_size]]
    return labels, min_d2


# --- Initialisation: k-means++ -------------------------------------------------

def kmeans_plus_plus(X: np.ndarray, n_clusters: int, rng: np.random.Generator) -> np.ndarray:
    """Choose the starting centroids among the records with k-means++.

    1. The first centroid is a record chosen uniformly at random.
    2. Every next centroid is a record chosen with probability proportional to
       D(x)^2, the squared distance from x to its nearest centroid chosen so far.
       Far records are more likely to be picked, so centroids start spread out.
    """
    n = len(X)
    centroids = np.empty((n_clusters, X.shape[1]))
    first = rng.integers(n)
    centroids[0] = X[first]
    d2 = np.sum((X - X[first]) ** 2, axis=1)                  # D(x)^2 for every record
    for i in range(1, n_clusters):
        total = d2.sum()
        if total == 0:
            # Every record already coincides with a centroid (many duplicates):
            # any choice is as good as another.
            idx = rng.integers(n)
        else:
            idx = rng.choice(n, p=d2 / total)
        centroids[i] = X[idx]
        d2 = np.minimum(d2, np.sum((X - X[idx]) ** 2, axis=1))  # update D(x)^2
    return centroids


# --- Lloyd's algorithm ---------------------------------------------------------

def lloyd(
    X: np.ndarray, centroids: np.ndarray, max_iter: int = 300, block_size: int = 2048
) -> dict:
    """Run Lloyd's iterations from the given centroids.

    Stops when no record changes group (converged) or after max_iter iterations.
    If a group becomes empty its centroid is kept where it was; such a group simply
    has no records at the end.
    """
    centroids = centroids.copy()
    n_clusters, n_features = centroids.shape
    labels = None
    converged = False
    for iteration in range(1, max_iter + 1):
        # (a) assignment step
        new_labels, min_d2 = nearest_centroid(X, centroids, block_size)
        if labels is not None and np.array_equal(new_labels, labels):
            converged = True
            break
        labels = new_labels
        # (b) update step: mean of the records of every group.
        # np.bincount with weights adds up the values of each group in one call.
        counts = np.bincount(labels, minlength=n_clusters)
        sums = np.column_stack([
            np.bincount(labels, weights=X[:, j], minlength=n_clusters) for j in range(n_features)
        ])
        non_empty = counts > 0
        centroids[non_empty] = sums[non_empty] / counts[non_empty, None]
    return {
        "labels": labels,
        "centroids": centroids,
        "inertia": float(min_d2.sum()),
        "n_iter": iteration,
        "converged": converged,
    }


def kmeans(
    X: np.ndarray,
    n_clusters: int,
    n_init: int = 10,
    max_iter: int = 300,
    seed: int = 42,
    block_size: int = 2048,
) -> dict:
    """K-means: n_init runs of (k-means++ then Lloyd); keep the run with the lowest inertia.

    All randomness comes from one generator created from `seed`, so the same seed
    always gives the same result.
    """
    if not 1 <= n_clusters <= len(X):
        raise ValueError(f"n_clusters must be between 1 and {len(X)}, got {n_clusters}")
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(n_init):
        start = kmeans_plus_plus(X, n_clusters, rng)
        run = lloyd(X, start, max_iter, block_size)
        if best is None or run["inertia"] < best["inertia"]:
            best = run
    return best


# --- Microaggregation ----------------------------------------------------------

def kmeans_microaggregation(
    df: pd.DataFrame,
    qi: list[str],
    categorical: list[str],
    k: int,
    n_init: int = 10,
    max_iter: int = 300,
    seed: int = 42,
    block_size: int = 2048,
) -> tuple[pd.DataFrame, np.ndarray, dict]:
    """Anonymize `df` so that every record shares its QI values with >= k-1 others.

    df          : the train split (with row_id and every other column).
    qi          : quasi-identifier columns (from configs/data.yaml).
    categorical : categorical columns of the dataset; QIs listed here get the group
                  mode, the other QIs get the group mean.
    k           : minimum group size (the k of k-anonymity).

    Returns (anonymized df, group label of every record, details of the run).
    """
    numeric_qi, categorical_qi = split_qi(qi, categorical)

    # 1. Scale the QIs (mean and std learned on this data, i.e. on train).
    X = df[qi].to_numpy(dtype=float)
    mean, std = fit_scaler(X)
    Z = scale(X, mean, std)

    # 2. K-means with about k records per group, then repair the groups smaller than k.
    n_clusters = max(1, len(df) // k)
    result = kmeans(Z, n_clusters, n_init, max_iter, seed, block_size)
    n_groups_kmeans = len(np.unique(result["labels"]))        # empty groups do not count
    labels = enforce_min_group_size(Z, result["labels"], k)

    # 3. Replace the QIs by the group mean / mode (in real units).
    anonymized = aggregate(df, labels, numeric_qi, categorical_qi)

    details = {
        "n_clusters": n_clusters,
        "n_groups_kmeans": n_groups_kmeans,
        "n_groups_final": len(np.unique(labels)),
        "inertia": result["inertia"],
        "n_iter": result["n_iter"],
        "converged": result["converged"],
    }
    return anonymized, labels, details
