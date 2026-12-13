"""Tests for K-means microaggregation, the minimum-group-size repair and information loss.

Small hand-computed examples check each building block; a synthetic dataset checks
the rules of the full method; the last test runs the whole pipeline on the real
Cleveland data (skipped if data/raw/processed.cleveland.data is missing).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from anonml.anonymization import base, info_loss
from anonml.anonymization.kmeans_microagg import (
    kmeans,
    kmeans_microaggregation,
    kmeans_plus_plus,
    nearest_centroid,
)
from anonml.anonymization.pipeline import log_experiment, run_anonymization
from anonml.eda.pipeline import prepare_data

QI = ["age", "sex", "chol"]
CATEGORICAL = ["sex", "cp"]


@pytest.fixture
def records() -> pd.DataFrame:
    """60 fake records with the same layout as train.csv (row_id + QIs + other columns)."""
    rng = np.random.default_rng(0)
    n = 60
    return pd.DataFrame({
        "row_id": rng.permutation(1000)[:n],
        "age": rng.integers(30, 78, n).astype(float),
        "sex": rng.integers(0, 2, n).astype(float),
        "cp": rng.integers(1, 5, n).astype(float),
        "chol": rng.normal(245, 50, n).round(),
        "num": rng.integers(0, 5, n),
    })


# --- Building blocks (hand-computed) ---------------------------------------------

def test_scaler_gives_zero_mean_unit_std_and_handles_constant_columns():
    X = np.array([[1.0, 5.0], [3.0, 5.0]])
    mean, std = base.fit_scaler(X)
    Z = base.scale(X, mean, std)
    assert np.allclose(Z[:, 0], [-1, 1])
    assert np.allclose(Z[:, 1], [0, 0])          # constant column: no division by zero


def test_small_group_is_merged_with_nearest_group():
    # Groups: 0 -> {0, 0.1, 0.2} (centroid 0.1); 1 -> {10} (too small);
    # 2 -> {11, 11.1, 11.2} (centroid 11.1). Group 1 is closer to group 2.
    X = np.array([[0.0], [0.1], [0.2], [10.0], [11.0], [11.1], [11.2]])
    labels = np.array([0, 0, 0, 1, 2, 2, 2])
    new = base.enforce_min_group_size(X, labels, k=3)
    assert new.tolist() == [0, 0, 0, 1, 1, 1, 1]


def test_merge_loop_until_every_group_has_k():
    # Three singletons next to each other: one merge is not enough for k = 3.
    X = np.array([[0.0], [1.0], [2.0], [50.0], [51.0], [52.0]])
    labels = np.array([0, 1, 2, 3, 3, 3])
    new = base.enforce_min_group_size(X, labels, k=3)
    assert np.bincount(new).min() >= 3
    assert new.tolist() == [0, 0, 0, 1, 1, 1]


def test_aggregate_uses_mean_for_numeric_and_mode_for_categorical():
    df = pd.DataFrame({
        "age": [40.0, 50.0, 60.0, 61.0, 62.0],
        "sex": [1.0, 0.0, 1.0, 1.0, 0.0],
        "num": [0, 1, 2, 3, 4],
    })
    out = base.aggregate(df, np.array([0, 0, 1, 1, 1]), ["age"], ["sex"])
    assert out["age"].tolist() == [45.0, 45.0, 61.0, 61.0, 61.0]
    assert out["sex"].tolist() == [0.0, 0.0, 1.0, 1.0, 1.0]   # group 0 tie -> smallest code
    assert out["num"].tolist() == df["num"].tolist()           # not a QI: unchanged


def test_nearest_centroid_in_blocks_matches_brute_force():
    rng = np.random.default_rng(1)
    X, C = rng.normal(size=(50, 3)), rng.normal(size=(7, 3))
    labels, d2 = nearest_centroid(X, C, block_size=8)          # several blocks
    brute = ((X[:, None, :] - C[None, :, :]) ** 2).sum(axis=2)
    assert labels.tolist() == brute.argmin(axis=1).tolist()
    assert np.allclose(d2, brute.min(axis=1))


def test_kmeans_plus_plus_picks_distinct_records():
    X = np.arange(10, dtype=float).reshape(-1, 1)
    C = kmeans_plus_plus(X, 4, np.random.default_rng(0))
    assert len(np.unique(C)) == 4 and set(C.ravel()) <= set(X.ravel())


def test_kmeans_finds_well_separated_blobs():
    rng = np.random.default_rng(2)
    centres = np.array([[0, 0], [10, 0], [0, 10]])
    X = np.vstack([c + rng.normal(scale=0.3, size=(5, 2)) for c in centres])
    result = kmeans(X, 3, n_init=3, seed=0)
    assert result["converged"]
    for blob in range(3):                                      # each blob = one label
        assert len(set(result["labels"][blob * 5:(blob + 1) * 5])) == 1
    assert len(set(result["labels"])) == 3


# --- Rules of K-means microaggregation -------------------------------------------

@pytest.mark.parametrize("k", [2, 3, 5, 7])
def test_microaggregation_is_k_anonymous(records, k):
    anon, labels, details = kmeans_microaggregation(records, QI, CATEGORICAL, k, n_init=2)
    assert np.bincount(labels).min() >= k                      # every group has >= k records
    assert info_loss.k_anonymity(anon, QI) >= k                # checked on the released table
    assert details["n_clusters"] == len(records) // k


def test_microaggregation_keeps_rows_and_other_columns(records):
    anon, _, _ = kmeans_microaggregation(records, QI, CATEGORICAL, 5, n_init=2)
    assert len(anon) == len(records)
    assert anon["row_id"].tolist() == records["row_id"].tolist()   # same order
    others = ["row_id", "cp", "num"]
    pd.testing.assert_frame_equal(anon[others], records[others])
    assert list(anon.columns) == list(records.columns)
    assert set(anon["sex"]) <= {0.0, 1.0}                       # mode keeps valid codes


def test_same_seed_same_output(records):
    a, la, _ = kmeans_microaggregation(records, QI, CATEGORICAL, 3, n_init=2, seed=7)
    b, lb, _ = kmeans_microaggregation(records, QI, CATEGORICAL, 3, n_init=2, seed=7)
    pd.testing.assert_frame_equal(a, b)
    assert la.tolist() == lb.tolist()


def test_k_larger_than_data_fails(records):
    with pytest.raises(ValueError):
        kmeans_microaggregation(records.head(4), QI, CATEGORICAL, 5)


# --- Information loss ------------------------------------------------------------

def test_il_ratio_limits():
    df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 6.0], "b": [0.0, 1.0, 0.0, 1.0]})
    Z, Z_same = info_loss.scaled_pair(df, df, ["a", "b"])
    assert info_loss.il_ratio(Z, Z_same) == 0                  # nothing changed
    means = df.copy()
    means[:] = df.mean().to_numpy()                            # one single group
    Z, Z_mean = info_loss.scaled_pair(df, means, ["a", "b"])
    assert info_loss.il_ratio(Z, Z_mean) == pytest.approx(100)


def test_sse_hand_computed():
    Z = np.array([[0.0, 1.0], [2.0, 3.0]])
    Y = np.array([[1.0, 1.0], [2.0, 1.0]])
    assert info_loss.sse(Z, Y) == 1 + 4                         # (0-1)^2 + (3-1)^2
    assert info_loss.sst(Z) == 1 + 1 + 1 + 1                    # every value is 1 from its column mean


def test_sensitive_homogeneity_hand_computed():
    df = pd.DataFrame({"num": [0, 0, 0, 1, 2, 2]})
    h = info_loss.sensitive_homogeneity(df, np.array([0, 0, 0, 1, 1, 1]), "num")
    assert h["pct_groups_homogeneous"] == 50                   # group 0 is all num = 0
    assert h["min_distinct"] == 1
    assert h["mean_majority_share"] == pytest.approx((1 + 2 / 3) / 2)


# --- Pipeline --------------------------------------------------------------------

def test_log_experiment_appends_rows(tmp_path):
    log = tmp_path / "experiments.csv"
    log.write_text("id,date,method,info_loss,notes", encoding="utf-8")   # no final newline
    log_experiment(log, {"date": "2026-12-03", "method": "kmeans", "info_loss": 1.5})
    log_experiment(log, {"date": "2026-12-03", "method": "kmeans", "unknown_column": 0})
    table = pd.read_csv(log)
    assert table["id"].tolist() == [1, 2]
    assert table["info_loss"].iloc[0] == 1.5


def test_pipeline_on_real_train_split(raw_df, tmp_outputs, tmp_path):
    prepare_data(tmp_outputs)                                  # writes train.csv to tmp
    log = tmp_path / "experiments.csv"
    log.write_text("id,date,author,method,min_group_size,seed,info_loss,notes\n", encoding="utf-8")
    anon_cfg = {
        "methods": ["kmeans", "mdav"],
        "min_group_size": [3, 5, 10],
        "seed": 42,
        "kmeans": {"n_init": 2, "max_iter": 300, "block_size": 2048},
        "output_dir": str(tmp_path / "anonymized"),
        "experiments_log": str(log),
    }
    summary = run_anonymization(anon_cfg, data_cfg=tmp_outputs)
    assert (summary["observed_k"] >= summary["min_group_size"]).all()
    # Larger groups -> more information lost (checked within each method).
    for _, runs in summary.groupby("method"):
        assert runs["il_ratio"].is_monotonic_increasing
    for method in ("kmeans", "mdav"):
        for k in (3, 5, 10):
            out = pd.read_csv(tmp_path / "anonymized" / "cleveland" / f"{method}_k{k}.csv")
            assert len(out) == 212
    log_table = pd.read_csv(log)
    assert len(log_table) == 6
    # MDAV is deterministic: its seed is left empty in the log.
    assert log_table.loc[log_table["method"] == "mdav", "seed"].isna().all()
