"""Split given as numbers of rows (Ulianova) instead of fractions (Cleveland)."""
import numpy as np
import pandas as pd
import pytest

from anonml.config import validate_data_config
from anonml.data.splits import is_row_counts, split_data


def toy(n=700, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame({"x": rng.normal(size=n), "y": rng.integers(0, 2, size=n)})


def test_row_counts_give_exact_sizes_and_keep_strata():
    df = toy()
    cfg = {"split": {"train": 400, "val": 150, "test": 150}, "seed": 42, "stratify": "y"}
    train, val, test = split_data(df, cfg)
    assert (len(train), len(val), len(test)) == (400, 150, 150)
    # Disjoint and complete: every row is in exactly one split.
    ids = list(train.index) + list(val.index) + list(test.index)
    assert sorted(ids) == list(df.index)
    # Stratified: the share of y = 1 is the same in every split (up to one row).
    share = df.y.mean()
    for part in (train, val, test):
        assert abs(part.y.mean() - share) <= 1 / len(part) + 1e-12


def test_row_counts_must_use_every_row():
    cfg = {"split": {"train": 400, "val": 150, "test": 100}, "seed": 42, "stratify": "y"}
    with pytest.raises(ValueError, match="add up to 650"):
        split_data(toy(), cfg)


def test_fractions_unchanged():
    """The fraction path (Cleveland) gives the same rows as before the change."""
    df = toy(303)
    cfg = {"split": {"train": 0.70, "val": 0.15, "test": 0.15}, "seed": 42, "stratify": "y"}
    from sklearn.model_selection import train_test_split
    train_ref, rest = train_test_split(df, test_size=0.30, stratify=df.y, random_state=42)
    val_ref, test_ref = train_test_split(rest, test_size=0.15 / 0.30, stratify=rest.y,
                                         random_state=42)
    train, val, test = split_data(df, cfg)
    assert train.index.equals(train_ref.sort_index().index)
    assert val.index.equals(val_ref.sort_index().index)
    assert test.index.equals(test_ref.sort_index().index)


def test_is_row_counts():
    assert is_row_counts({"train": 4000, "val": 1500, "test": 1500})
    assert not is_row_counts({"train": 0.7, "val": 0.15, "test": 0.15})


def ulianova_like_cfg(split, subsample_n=7000):
    return {
        "name": "toy", "raw_file": "x.csv", "columns": ["id", "a", "b", "t"], "header": 0,
        "separator": ";", "na_values": [], "expected": {"rows": None, "columns": None, "sha256": None},
        "allowed_values": {"b": [0, 1], "t": [0, 1]}, "drop_identifiers": ["id"],
        "subsample": {"n": subsample_n, "seed": 42, "stratify": "t"},
        "target": "t", "binarize_target": {"enabled": False},
        "quasi_identifiers": ["a", "b"], "sensitive": ["t"],
        "numeric": ["a"], "categorical": ["b"], "missing_strategy": {},
        "split": split, "stratify": "t", "seed": 42, "output": {},
    }


def test_config_accepts_counts_that_match_subsample():
    validate_data_config(ulianova_like_cfg({"train": 4000, "val": 1500, "test": 1500}))


def test_config_rejects_counts_that_do_not_match_subsample():
    with pytest.raises(ValueError, match="subsample n = 7000"):
        validate_data_config(ulianova_like_cfg({"train": 4000, "val": 1500, "test": 1000}))


def test_config_rejects_mix_of_counts_and_fractions():
    with pytest.raises(ValueError, match="all fractions or all row counts"):
        validate_data_config(ulianova_like_cfg({"train": 4000, "val": 0.15, "test": 0.15}))
