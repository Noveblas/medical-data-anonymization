"""Inspection of anonymization runs: qualitative examples and error analysis.

Used by notebooks/03_anonymization.ipynb. Nothing here changes the data or the
metrics of the pipeline: these functions read the saved runs and build tables
(before/after examples, most distorted records, effect of the merge step,
homogeneity of the diagnosis) and a 2D projection (PCA) for the figures.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from anonml.anonymization import info_loss
from anonml.anonymization.base import fit_scaler, scale
from anonml.anonymization.kmeans_microagg import kmeans
from anonml.anonymization.pipeline import run_paths

# --- Loading ---------------------------------------------------------------------

def load_run(
    anon_cfg: dict, data_cfg: dict, train: pd.DataFrame, method: str, k: int
) -> tuple[pd.DataFrame, np.ndarray]:
    """Read one saved run: (anonymized train, group label of every record).

    Both files must have the same row_id order as train.csv; if they do not (e.g.
    train.csv was regenerated after anonymizing) the run must be redone.
    """
    paths = run_paths(anon_cfg, data_cfg, f"{method}_k{k}")
    for path in paths.values():
        if not path.exists():
            raise FileNotFoundError(f"{path} not found: run anonml-anonymize first")
    anonymized = pd.read_csv(paths["anonymized"])
    groups = pd.read_csv(paths["groups"])
    if not (anonymized["row_id"].equals(train["row_id"]) and groups["row_id"].equals(train["row_id"])):
        raise RuntimeError(f"{method}_k{k} does not match train.csv: run anonml-anonymize again")
    return anonymized, groups["group"].to_numpy()


def group_size_of_each_record(labels: np.ndarray) -> np.ndarray:
    """Size of the group every record belongs to (labels are 0..G-1)."""
    return np.bincount(labels)[labels]


# --- Qualitative examples ----------------------------------------------------------

def before_after(
    train: pd.DataFrame,
    anonymized: pd.DataFrame,
    labels: np.ndarray,
    qi: list[str],
    row_ids=None,
) -> pd.DataFrame:
    """Original and anonymized QIs side by side (`age`, `age_anon`, ...), with group and size.

    row_ids: records to show (all if None). Rows keep the order of train.csv.
    """
    table = pd.DataFrame({"row_id": train["row_id"]})
    for col in qi:
        table[col] = train[col]
        table[f"{col}_anon"] = anonymized[col]
    table["group"] = labels
    table["group_size"] = group_size_of_each_record(labels)
    if row_ids is not None:
        table = table[table["row_id"].isin(row_ids)]
    return table


def record_distortion(
    train: pd.DataFrame, anonymized: pd.DataFrame, labels: np.ndarray, qi: list[str]
) -> pd.DataFrame:
    """Every record with its share of the information loss, most distorted first.

    sq_error   : sum over QIs of (z_original - z_anonymized)^2, i.e. the record's
                 term in SSE (same scaling as info_loss: mean/std of the original train).
    pct_of_sse : that term as % of the total SSE of the run.
    """
    Z_orig, Z_anon = info_loss.scaled_pair(train, anonymized, qi)
    sq_error = np.sum((Z_orig - Z_anon) ** 2, axis=1)
    table = before_after(train, anonymized, labels, qi)
    table["sq_error"] = sq_error
    table["pct_of_sse"] = 100 * sq_error / sq_error.sum()
    return table.sort_values("sq_error", ascending=False, kind="stable")


# --- K-means merge step ------------------------------------------------------------

def kmeans_labels_before_merge(
    df: pd.DataFrame, qi: list[str], k: int, seed: int, **params
) -> np.ndarray:
    """K-means groups BEFORE base.enforce_min_group_size merges the small ones.

    Repeats steps 1-2 of kmeans_microaggregation with the same inputs (same scaling,
    n // k clusters, same seed and parameters), so it is the same K-means run.
    """
    X = df[qi].to_numpy(dtype=float)
    mean, std = fit_scaler(X)
    n_clusters = max(1, len(df) // k)
    return kmeans(scale(X, mean, std), n_clusters, seed=seed, **params)["labels"]


def merge_effect(before: np.ndarray, after: np.ndarray, k: int) -> dict:
    """What the merge step changed: groups below k before, and merged groups after."""
    _, sizes_before = np.unique(before, return_counts=True)     # empty clusters not counted
    _, sizes_after = np.unique(after, return_counts=True)
    # A final group is "merged" if its records came from more than one K-means group.
    pairs = pd.DataFrame({"before": before, "after": after}).drop_duplicates()
    sources = pairs.groupby("after").size()
    merged = sources.index[sources > 1]
    return {
        "groups_kmeans": len(sizes_before),
        "groups_smaller_than_k": int((sizes_before < k).sum()),
        "records_in_groups_smaller_than_k": int(sizes_before[sizes_before < k].sum()),
        "largest_group_kmeans": int(sizes_before.max()),
        "groups_final": len(sizes_after),
        "final_groups_from_merges": len(merged),
        "records_in_merged_groups": int(np.isin(after, merged).sum()),
        "largest_group_final": int(sizes_after.max()),
    }


# --- Homogeneity of the diagnosis --------------------------------------------------

def homogeneity_table(train: pd.DataFrame, runs: dict, columns: list[str]) -> pd.DataFrame:
    """info_loss.sensitive_homogeneity for every run and every column (e.g. num, num_bin).

    runs: {run name: group labels}. One row per (run, column).
    """
    rows = [
        {"run": name, "column": col, **info_loss.sensitive_homogeneity(train, labels, col)}
        for name, labels in runs.items()
        for col in columns
    ]
    return pd.DataFrame(rows)


# --- 2D projection (PCA with NumPy) ------------------------------------------------

def pca_fit(Z: np.ndarray, n_components: int = 2) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Principal components of Z via SVD: (center, components, explained variance ratio).

    Centered data Zc = U S V^T. The rows of V^T are the principal directions,
    ordered by variance; the variance along direction i is proportional to S_i^2.
    """
    center = Z.mean(axis=0)
    _, S, Vt = np.linalg.svd(Z - center, full_matrices=False)
    explained = S**2 / np.sum(S**2)
    return center, Vt[:n_components], explained[:n_components]


def pca_projection(
    train: pd.DataFrame, anonymized: pd.DataFrame, qi: list[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """2D coordinates of the original and anonymized records, on the PCA of the original.

    Both tables are scaled with the mean/std of the original train (as in info_loss)
    and projected on the SAME components, so the anonymized points can be drawn
    next to the records they replace. Returns (original 2D, anonymized 2D, explained).
    """
    Z_orig, Z_anon = info_loss.scaled_pair(train, anonymized, qi)
    center, components, explained = pca_fit(Z_orig)
    return (Z_orig - center) @ components.T, (Z_anon - center) @ components.T, explained
