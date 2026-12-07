"""Tests for the inspection helpers used by notebooks/03_anonymization.ipynb."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from anonml.anonymization import analysis, info_loss
from anonml.anonymization.kmeans_microagg import kmeans_microaggregation

QI = ["age", "sex", "chol"]
CATEGORICAL = ["sex", "cp"]


@pytest.fixture
def records() -> pd.DataFrame:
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


def test_group_size_of_each_record():
    assert analysis.group_size_of_each_record(np.array([0, 1, 0, 2, 0])).tolist() == [3, 1, 3, 1, 3]


def test_pca_of_points_on_a_line():
    # Points on the line y = 2x: the first component explains all the variance
    # and points along (1, 2)/sqrt(5) (up to its sign).
    Z = np.array([[0.0, 0.0], [1.0, 2.0], [2.0, 4.0], [3.0, 6.0]])
    center, components, explained = analysis.pca_fit(Z)
    assert np.allclose(center, [1.5, 3.0])
    assert explained[0] == pytest.approx(1.0)
    assert np.allclose(np.abs(components[0]), np.array([1, 2]) / np.sqrt(5))


def test_merge_effect_hand_computed():
    # K-means groups: 0 -> 3 records, 1 -> 1 record, 2 -> 2 records (k = 3).
    # After merging, groups 1 and 2 form one final group of 3 records.
    before = np.array([0, 0, 0, 1, 2, 2])
    after = np.array([0, 0, 0, 1, 1, 1])
    effect = analysis.merge_effect(before, after, k=3)
    assert effect["groups_kmeans"] == 3
    assert effect["groups_smaller_than_k"] == 2
    assert effect["records_in_groups_smaller_than_k"] == 3
    assert effect["groups_final"] == 2
    assert effect["final_groups_from_merges"] == 1
    assert effect["records_in_merged_groups"] == 3
    assert effect["largest_group_kmeans"] == 3 and effect["largest_group_final"] == 3


def test_labels_before_merge_match_the_kmeans_run(records):
    _, labels, details = kmeans_microaggregation(records, QI, CATEGORICAL, 3, n_init=2, seed=7)
    before = analysis.kmeans_labels_before_merge(records, QI, 3, seed=7, n_init=2)
    assert len(np.unique(before)) == details["n_groups_kmeans"]
    # Merging only joins whole K-means groups: records together before stay together.
    pairs = pd.DataFrame({"before": before, "after": labels}).drop_duplicates()
    assert pairs["before"].is_unique


def test_record_distortion_adds_up_to_sse(records):
    anon, labels, _ = kmeans_microaggregation(records, QI, CATEGORICAL, 5, n_init=2)
    table = analysis.record_distortion(records, anon, labels, QI)
    Z_orig, Z_anon = info_loss.scaled_pair(records, anon, QI)
    assert table["sq_error"].sum() == pytest.approx(info_loss.sse(Z_orig, Z_anon))
    assert table["pct_of_sse"].sum() == pytest.approx(100)
    assert table["sq_error"].is_monotonic_decreasing
    assert {"age", "age_anon", "group", "group_size"} <= set(table.columns)


def test_homogeneity_table_hand_computed():
    df = pd.DataFrame({"num": [0, 0, 1, 2, 3, 3], "num_bin": [0, 0, 1, 1, 1, 1]})
    table = analysis.homogeneity_table(df, {"run": np.array([0, 0, 1, 1, 2, 2])}, ["num", "num_bin"])
    pct = dict(zip(table["column"], table["pct_groups_homogeneous"]))
    assert pct["num"] == pytest.approx(200 / 3)      # groups 0 and 2
    assert pct["num_bin"] == pytest.approx(100)      # every group
