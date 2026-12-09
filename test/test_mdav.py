"""Tests for MDAV microaggregation (the non-ML baseline).

Hand-computed examples check the grouping steps and the tie rule; a synthetic
dataset checks the rules of the full method (group sizes k..2k-1, k-anonymity,
rows and other columns kept, deterministic output).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from anonml.anonymization import info_loss
from anonml.anonymization.mdav import mdav_groups, mdav_microaggregation

QI = ["age", "sex", "chol"]
CATEGORICAL = ["sex", "cp"]


@pytest.fixture
def records() -> pd.DataFrame:
    """61 fake records with the same layout as train.csv (61 is not a multiple of any k used)."""
    rng = np.random.default_rng(0)
    n = 61
    return pd.DataFrame({
        "row_id": rng.permutation(1000)[:n],
        "age": rng.integers(30, 78, n).astype(float),
        "sex": rng.integers(0, 2, n).astype(float),
        "cp": rng.integers(1, 5, n).astype(float),
        "chol": rng.normal(245, 50, n).round(),
        "num": rng.integers(0, 5, n),
    })


# --- Hand-computed examples ------------------------------------------------------

def test_mdav_hand_computed_example():
    # 9 points in 1D, k = 2 (3k = 6, 2k = 4).
    # Round 1 (9 left): centroid 73/9 = 8.1. Farthest is 21 (row 8): group 0 = {21, 20}.
    #   Farthest from 21 is 0 (row 0): group 1 = {0, 1}.
    # 5 left (between 2k and 3k-1): {2, 4, 5, 9, 11}, centroid 6.2. Farthest is 11 (4.8
    #   vs 4.2 for 2): group 2 = {11, 9}.
    # 3 left (< 2k): group 3 = {2, 4, 5}.
    Z = np.array([0, 1, 2, 4, 5, 9, 11, 20, 21], dtype=float).reshape(-1, 1)
    assert mdav_groups(Z, k=2).tolist() == [1, 1, 3, 3, 3, 2, 2, 0, 0]


def test_ties_go_to_lowest_row_and_center_stays_in_its_group():
    # All records identical: every distance is 0. The farthest record is row 0, its
    # nearest is row 1; rows 2 and 3 form the last group.
    Z = np.zeros((4, 2))
    assert mdav_groups(Z, k=2).tolist() == [0, 0, 1, 1]


def test_fewer_than_2k_records_form_one_group():
    Z = np.array([[0.0], [5.0], [9.0]])
    assert mdav_groups(Z, k=2).tolist() == [0, 0, 0]


def test_k_larger_than_data_fails():
    with pytest.raises(ValueError):
        mdav_groups(np.zeros((4, 1)), k=5)


# --- Rules of MDAV microaggregation ----------------------------------------------

@pytest.mark.parametrize("k", [2, 3, 5, 7, 10])
def test_group_sizes_between_k_and_2k_minus_1(records, k):
    anon, labels, details = mdav_microaggregation(records, QI, CATEGORICAL, k)
    sizes = np.bincount(labels)
    assert sizes.min() >= k and sizes.max() <= 2 * k - 1
    assert info_loss.k_anonymity(anon, QI) >= k                # checked on the released table
    assert details["n_groups_final"] == len(sizes)


def test_mdav_keeps_rows_and_other_columns(records):
    anon, _, _ = mdav_microaggregation(records, QI, CATEGORICAL, 5)
    assert len(anon) == len(records)
    assert anon["row_id"].tolist() == records["row_id"].tolist()   # same order
    others = ["row_id", "cp", "num"]
    pd.testing.assert_frame_equal(anon[others], records[others])
    assert list(anon.columns) == list(records.columns)
    assert set(anon["sex"]) <= {0.0, 1.0}                       # mode keeps valid codes


def test_mdav_is_deterministic(records):
    a, la, _ = mdav_microaggregation(records, QI, CATEGORICAL, 3)
    b, lb, _ = mdav_microaggregation(records, QI, CATEGORICAL, 3)
    pd.testing.assert_frame_equal(a, b)
    assert la.tolist() == lb.tolist()
