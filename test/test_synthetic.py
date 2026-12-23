"""Tests for the synthetic data module (shared steps and pipeline integration).

No model is downloaded: the shared steps are tested on made-up records, and the
pipeline is run with a fake generator in place of TabPFN. One optional test uses
the real TabPFN; it only runs with RUN_SLOW_TESTS=1, a GPU and TABPFN_TOKEN.
"""
from __future__ import annotations

import importlib.util
import os

import numpy as np
import pandas as pd
import pytest

from anonml.anonymization import pipeline, synthetic

COLUMNS = ["age", "sex", "cp", "trestbps", "chol", "fbs", "restecg", "thalach",
           "exang", "oldpeak", "slope", "ca", "thal", "num"]


def fake_records(n: int, seed: int = 0) -> pd.DataFrame:
    """n made-up records with the layout and the codes of train.csv (floats, num as int)."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame({
        "row_id": np.arange(n),
        "age": rng.integers(30, 78, n).astype(float),
        "sex": rng.integers(0, 2, n).astype(float),
        "cp": rng.integers(1, 5, n).astype(float),
        "trestbps": rng.integers(95, 200, n).astype(float),
        "chol": rng.integers(130, 560, n).astype(float),
        "fbs": rng.integers(0, 2, n).astype(float),
        "restecg": rng.integers(0, 3, n).astype(float),
        "thalach": rng.integers(70, 200, n).astype(float),
        "exang": rng.integers(0, 2, n).astype(float),
        "oldpeak": rng.integers(0, 62, n) / 10,
        "slope": rng.integers(1, 4, n).astype(float),
        "ca": rng.integers(0, 4, n).astype(float),
        "thal": rng.choice([3.0, 6.0, 7.0], n),
        "num": rng.integers(0, 5, n),
    })


@pytest.fixture
def train() -> pd.DataFrame:
    return fake_records(40)


# --- TabPFN index conversion --------------------------------------------------------

def test_indices_to_codes_by_hand():
    train = pd.DataFrame({"thal": [3.0, 6.0, 7.0, 3.0], "cp": [1.0, 2.0, 3.0, 4.0]})
    raw = pd.DataFrame({"thal": [0.0, 1.0, 2.0, 1.0], "cp": [0.0, 3.0, 1.0, 2.0]})
    out = synthetic.indices_to_codes(raw, train, ["thal", "cp"])
    assert out["thal"].tolist() == [3, 6, 7, 6]
    assert out["cp"].tolist() == [1, 4, 2, 3]        # index 0 -> code 1, index 3 -> code 4


def test_indices_out_of_range_become_missing_and_round_trip():
    train = pd.DataFrame({"thal": [3.0, 6.0, 7.0]})
    out = synthetic.indices_to_codes(pd.DataFrame({"thal": [3.0, 1.5]}), train, ["thal"])
    assert out["thal"].isna().all()
    encoded = synthetic.codes_to_indices(train, train, ["thal"])
    assert encoded["thal"].tolist() == [0, 1, 2]
    assert synthetic.indices_to_codes(encoded, train, ["thal"]).equals(train)


# --- Post-processing and validation -----------------------------------------------------

def test_postprocess_rounds_like_train(cfg, train):
    raw = train[COLUMNS].head(3).astype(float).copy()
    raw["age"] = [62.03, 41.6, 50.5]
    raw["chol"] = [233.4, 199.5001, 300.0]
    raw["oldpeak"] = [-0.0, -0.04, 1.26]
    out = synthetic.postprocess(raw, train, cfg)
    assert out["age"].tolist() == [62, 42, 50]       # round half to even: 50.5 -> 50
    assert out["chol"].tolist() == [233, 200, 300]
    assert out["oldpeak"].tolist() == [0.0, 0.0, 1.3]
    assert not np.signbit(out["oldpeak"]).any()      # no -0.0 left


def test_validate_discards_and_counts(cfg, train):
    rows = train[COLUMNS].head(6).copy()
    rows.loc[0, "thal"] = 5.0                         # unknown code
    rows.loc[1, "cp"] = 0.0                           # index not converted: unknown code
    rows.loc[2, "chol"] = np.nan                      # missing value
    low, high = train["age"].min(), train["age"].max()
    rows.loc[3, "age"] = high + 0.6 * (high - low)    # outside the widened range
    rows.loc[4, "age"] = high + 0.4 * (high - low)    # outside train, inside the margin: kept
    valid, discarded = synthetic.validate(rows, train, cfg)
    assert discarded == 4
    assert len(valid) == 2
    assert valid["num"].dtype == train["num"].dtype


def test_add_num_bin_follows_num(cfg, train):
    rows = synthetic.add_num_bin(train[COLUMNS], cfg)
    assert (rows["num_bin"] == (rows["num"] > 0).astype(int)).all()


def test_generate_valid_rows_retries_until_enough(cfg, train):
    calls = []

    def half_invalid(train, data_cfg, n_samples, seed):
        calls.append((n_samples, seed))
        rows = train[COLUMNS].head(n_samples).copy()
        rows.loc[rows.index[: n_samples // 2], "thal"] = 5.0     # first half invalid
        return rows

    rows, stats = synthetic.generate_valid_rows(half_invalid, train, cfg, 8, seed=42)
    assert calls == [(8, 42), (4, 43), (2, 44)]       # asks only for the missing rows
    assert stats["n_generated"] == 14
    assert stats["n_discarded"] == 7
    assert stats["n_valid"] == len(rows) == 7         # stops after MAX_ATTEMPTS = 3


# --- Privacy metrics -------------------------------------------------------------------

def test_privacy_metrics_exact_copy(cfg, train):
    copy = train[COLUMNS].iloc[[5]]
    far = train[COLUMNS].iloc[[0]].copy()
    far["chol"] = 1000.0
    synth = pd.concat([copy, far], ignore_index=True)
    metrics = synthetic.privacy_metrics(synth, train, cfg)
    assert metrics["exact_copies"] == 1
    assert metrics["dcr_min"] == 0
    assert metrics["dcr_pct_zero"] == 50
    synthetic_dcr, _ = synthetic.dcr(synth, train, cfg)
    assert synthetic_dcr[0] == 0 and synthetic_dcr[1] > 0


def test_reference_dcr_does_not_count_itself(cfg, train):
    # All train rows are different, so the distance to the closest OTHER row is > 0.
    _, reference = synthetic.dcr(train, train, cfg)
    assert len(reference) == len(train)
    assert (reference > 0).all()
    # A duplicated record is a different record with the same values: distance 0.
    doubled = pd.concat([train, train.iloc[[0]]], ignore_index=True)
    _, reference = synthetic.dcr(doubled, doubled, cfg)
    assert reference[0] == 0 and reference[-1] == 0


def test_nearest_distances_by_hand():
    A = np.array([[0.0, 0.0], [3.0, 4.0]])
    B = np.array([[3.0, 0.0], [3.0, 4.0]])
    assert synthetic.nearest_distances(A, B).tolist() == [3.0, 0.0]
    assert synthetic.nearest_distances(B, B, exclude_self=True).tolist() == [4.0, 4.0]


def test_utility_metrics_identical_data(cfg, train):
    tables = synthetic.utility_metrics(train, train, cfg)
    assert (tables["numeric"][["diff_mean", "diff_std"]] == 0).all().all()
    assert (tables["categorical"]["diff_pct"] == 0).all()
    assert set(tables["categorical"]["column"]) == set(cfg["categorical"] + ["num"])


# --- Pipeline with a fake generator ----------------------------------------------------

def test_pipeline_runs_synthetic_method_once(cfg, tmp_outputs, tmp_path, train, monkeypatch):
    train_path = tmp_path / "processed" / "cleveland" / "train.csv"
    train_path.parent.mkdir(parents=True)
    train.to_csv(train_path, index=False)

    def fake_generator(train, data_cfg, n_samples, seed, t, n_permutations):
        """Real rows with age + 3 years (no exact copies; enough to test the pipeline)."""
        rows = train[COLUMNS].sample(n_samples, random_state=seed, replace=True)
        return rows.assign(age=rows["age"] + 3).reset_index(drop=True)

    monkeypatch.setitem(pipeline.SYNTHETIC_METHODS, "tabpfn", fake_generator)
    log = tmp_path / "experiments.csv"
    log.write_text("id,date,author,level,method,variant,min_group_size,seed,info_loss,"
                   "reid_rate,dcr,exact_copies,metric_original,metric_anonymized,notes\n",
                   encoding="utf-8")
    anon_cfg = {
        "methods": ["tabpfn"],
        "min_group_size": [3, 5, 10],                  # ignored by synthetic methods
        "seed": 42,
        "tabpfn": {"n_samples": 25, "t": 1.0, "n_permutations": 3},
        "output_dir": str(tmp_path / "anonymized"),
        "experiments_log": str(log),
    }
    pipeline.run_anonymization(anon_cfg, data_cfg=tmp_outputs)

    out = pd.read_csv(tmp_path / "anonymized" / "cleveland" / "tabpfn.csv")
    assert list(out.columns) == COLUMNS + ["num_bin"]  # no row_id
    assert len(out) == 25
    assert (out["num_bin"] == (out["num"] > 0).astype(int)).all()

    log_table = pd.read_csv(log, keep_default_na=False)
    assert len(log_table) == 1                         # once, not once per k
    row = log_table.iloc[0]
    assert (row["level"], row["method"], row["variant"], row["seed"]) == ("medium", "tabpfn", "", 42)
    assert row["min_group_size"] == ""
    assert float(row["dcr"]) > 0 and int(row["exact_copies"]) == 0
    assert "n_permutations=3" in row["notes"]

    summary = pd.read_csv(tmp_path / "tables" / "cleveland" / "synthetic_summary.csv")
    assert summary["method"].tolist() == ["tabpfn"]


# --- Optional: real TabPFN --------------------------------------------------------------

def _gpu_available() -> bool:
    if importlib.util.find_spec("torch") is None:
        return False
    import torch

    return torch.cuda.is_available()


@pytest.mark.skipif(
    os.environ.get("RUN_SLOW_TESTS") != "1" or not os.environ.get("TABPFN_TOKEN")
    or not _gpu_available(),
    reason="slow: set RUN_SLOW_TESTS=1 (needs a GPU and TABPFN_TOKEN)",
)
def test_real_tabpfn_generates_valid_rows(cfg):
    from anonml.anonymization.pipeline import load_train

    train = load_train(cfg)
    rows, stats = synthetic.generate_valid_rows(
        synthetic.tabpfn_generate, train, cfg, 10, seed=42, t=1.0, n_permutations=1)
    assert len(rows) == 10
    print(stats)
    print(rows)
