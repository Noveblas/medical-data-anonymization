"""Tests for the privacy attacks.

Small hand-made tables check the logic of each attack. The tests on the real
released files are skipped if data/anonymized/cleveland/ is not available
(those files are not committed, see the README).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from anonml.attacks.attribute_inference import attribute_inference_attack, homogeneous_groups
from anonml.attacks.linkage import linkage_attack, summarize_linkage
from anonml.attacks.membership import (
    membership_distances,
    summarize_synthetic,
    synthetic_attacks,
)
from anonml.attacks.risk_metrics import check_groups, reconstruct_groups
from anonml.config import resolve_path

QI = ["age", "sex", "chol"]


@pytest.fixture
def original() -> pd.DataFrame:
    """6 people with unique QIs: two clear clusters (young / old)."""
    return pd.DataFrame({
        "row_id": [10, 11, 12, 20, 21, 22],
        "age": [30.0, 32.0, 34.0, 70.0, 72.0, 74.0],
        "sex": [1.0, 1.0, 1.0, 0.0, 0.0, 0.0],
        "chol": [200.0, 210.0, 220.0, 300.0, 310.0, 320.0],
    })


def microaggregate(df: pd.DataFrame, groups: list[int]) -> pd.DataFrame:
    """Replace age and chol by the group mean (sex is already constant per group)."""
    out = df.copy()
    for col in ["age", "chol"]:
        out[col] = df[col].groupby(groups).transform("mean")
    return out


# --- Linkage -----------------------------------------------------------------------

def test_linkage_on_original_data_reidentifies_everyone(original):
    # No anonymization: every QI combination is unique, so the attacker always wins.
    result = linkage_attack(original, original, QI)
    assert result["found"].all()
    assert (result["n_candidates"] == 1).all()
    assert summarize_linkage(result)["reid_rate"] == 1.0


def test_linkage_on_groups_of_three_gives_one_third(original):
    released = microaggregate(original, [0, 0, 0, 1, 1, 1])
    result = linkage_attack(original, released, QI)
    # Each target lands on its own group of 3: probability 1/3 for everyone.
    assert (result["n_candidates"] == 3).all()
    assert result["found"].all()
    assert np.allclose(result["p_reid"], 1 / 3)
    summary = summarize_linkage(result)
    assert summary["reid_rate"] == pytest.approx(1 / 3)
    assert summary["max_risk"] == pytest.approx(1 / 3)


def test_linkage_wrong_group_gives_zero(original):
    # A badly formed group: person 12 (age 34) is put with the old people, so its
    # released values are far from its real ones and the attacker lands elsewhere.
    released = microaggregate(original, [0, 0, 1, 1, 1, 1])
    released.loc[2, "sex"] = 0.0  # mode of its (old) group
    result = linkage_attack(original, released, QI).set_index("row_id")
    assert not result.loc[12, "found"]
    assert result.loc[12, "p_reid"] == 0.0


def test_linkage_does_not_depend_on_row_order(original):
    released = microaggregate(original, [0, 0, 0, 1, 1, 1])
    shuffled = released.sample(frac=1, random_state=0)
    a = linkage_attack(original, released, QI).set_index("row_id")
    b = linkage_attack(original, shuffled, QI).set_index("row_id")
    pd.testing.assert_frame_equal(a, b)


def test_linkage_requires_same_ids(original):
    released = original.copy()
    released.loc[0, "row_id"] = 999
    with pytest.raises(ValueError):
        linkage_attack(original, released, QI)


# --- Group reconstruction ------------------------------------------------------------

def test_reconstruct_groups(original):
    released = microaggregate(original, [0, 0, 0, 1, 1, 1])
    labels = reconstruct_groups(released, ["age", "chol"])
    assert len(set(labels)) == 2
    assert len(set(labels[:3])) == 1 and len(set(labels[3:])) == 1
    check_groups(released, labels, ["sex"], k=3, expected_groups=2)  # no error


def test_check_groups_detects_merged_groups(original):
    # Two groups with the same means would be merged; their modes of sex differ.
    released = microaggregate(original, [0, 0, 0, 1, 1, 1])
    released[["age", "chol"]] = 50.0
    labels = reconstruct_groups(released, ["age", "chol"])
    with pytest.raises(ValueError, match="sex"):
        check_groups(released, labels, ["sex"])


def test_check_groups_detects_small_group_and_wrong_count(original):
    released = microaggregate(original, [0, 0, 0, 1, 1, 1])
    labels = reconstruct_groups(released, ["age", "chol"])
    with pytest.raises(ValueError, match="fewer than k"):
        check_groups(released, labels, [], k=5)
    with pytest.raises(ValueError, match="expected"):
        check_groups(released, labels, [], expected_groups=3)


# --- Real released files (skipped if they are not available) -------------------------

ANON_DIR = resolve_path("data/anonymized/cleveland")
TRAIN = resolve_path("data/processed/cleveland/train.csv")
# Number of groups logged in results/experiments.csv for each released file.
EXPECTED_GROUPS = {"kmeans_k3": 40, "kmeans_k5": 28, "kmeans_k10": 13,
                   "mdav_k3": 70, "mdav_k5": 42, "mdav_k10": 21}


@pytest.mark.parametrize("name", sorted(EXPECTED_GROUPS))
def test_linkage_on_real_files(name, cfg):
    path = ANON_DIR / f"{name}.csv"
    if not (path.exists() and TRAIN.exists()):
        pytest.skip("Released files not found in data/anonymized/cleveland/")
    k = int(name.split("_k")[1])
    train, released = pd.read_csv(TRAIN), pd.read_csv(path)

    labels = reconstruct_groups(released, ["age", "trestbps", "chol"])
    check_groups(released, labels, ["sex", "fbs"], k=k, expected_groups=EXPECTED_GROUPS[name])

    summary = summarize_linkage(linkage_attack(train, released, cfg["quasi_identifiers"]))
    assert summary["max_risk"] <= 1 / k + 1e-12   # k-anonymity bounds the risk
    assert summary["reid_rate"] < 1.0


# --- Synthetic data: DCR train vs test and membership inference ----------------------

def fake_patients(cfg, n: int, seed: int) -> pd.DataFrame:
    """n random records with the 14 original columns (continuous values, all distinct)."""
    rng = np.random.default_rng(seed)
    return pd.DataFrame(rng.normal(size=(n, len(cfg["columns"]))), columns=cfg["columns"])


def test_copied_train_is_detected(cfg):
    train, test = fake_patients(cfg, 200, 0), fake_patients(cfg, 40, 1)
    synthetic = train.copy()                     # worst generator: copies train
    per_rep = synthetic_attacks(synthetic, train, test, cfg, repetitions=3, seed=0)
    assert (per_rep["mia_auc"] == 1.0).all()     # every member is at distance 0
    assert (per_rep["dcr_train"] < per_rep["dcr_test"]).all()
    summary = summarize_synthetic(per_rep, synthetic, train, test, cfg)
    assert summary["exact_copies_train"] == 200
    assert summary["people_copied"] == 200
    assert summary["exact_copies_test"] == 0


def test_independent_synthetic_gives_no_signal(cfg):
    # Synthetic rows from the same distribution but unrelated to train: the attacker
    # cannot tell members from non-members (AUC and closer_to_train near 0.5).
    train, test = fake_patients(cfg, 400, 0), fake_patients(cfg, 200, 1)
    synthetic = fake_patients(cfg, 400, 2)
    per_rep = synthetic_attacks(synthetic, train, test, cfg, repetitions=5, seed=0)
    summary = summarize_synthetic(per_rep, synthetic, train, test, cfg)
    assert abs(summary["mia_auc"] - 0.5) < 0.1
    assert abs(summary["closer_to_train"] - 0.5) < 0.1


def test_people_copied_counts_people_not_rows(cfg):
    train = fake_patients(cfg, 50, 0)
    # The same 2 people copied 10 times each, plus 5 new rows: 20 copied rows, 2 people.
    synthetic = pd.concat([train.iloc[[3]]] * 10 + [train.iloc[[7]]] * 10
                          + [fake_patients(cfg, 5, 1)], ignore_index=True)
    per_rep = pd.DataFrame({c: [0.5] for c in ["dcr_train", "dcr_test", "closer_to_train",
                                               "mia_auc"]})
    summary = summarize_synthetic(per_rep, synthetic, train, fake_patients(cfg, 10, 2), cfg)
    assert summary["exact_copies_train"] == 20
    assert summary["people_copied"] == 2


def test_membership_distances(cfg):
    train, test = fake_patients(cfg, 50, 0), fake_patients(cfg, 10, 1)
    d = membership_distances(train, train, test, cfg)   # synthetic = copy of train
    assert d["member"].sum() == 10 and (~d["member"]).sum() == 10
    assert (d.loc[d["member"], "distance"] == 0).all()  # members are published as is
    assert (d.loc[~d["member"], "distance"] > 0).all()


def test_synthetic_attacks_reproducible(cfg):
    train, test = fake_patients(cfg, 100, 0), fake_patients(cfg, 20, 1)
    synthetic = fake_patients(cfg, 100, 2)
    a = synthetic_attacks(synthetic, train, test, cfg, repetitions=2, seed=7)
    b = synthetic_attacks(synthetic, train, test, cfg, repetitions=2, seed=7)
    pd.testing.assert_frame_equal(a, b)


@pytest.mark.parametrize("name", ["tabpfn", "qwen_a", "qwen_b", "qwen_c"])
def test_synthetic_attacks_on_real_files(name, cfg):
    path, test_path = ANON_DIR / f"{name}.csv", resolve_path("data/processed/cleveland/test.csv")
    if not (path.exists() and TRAIN.exists() and test_path.exists()):
        pytest.skip("Synthetic files not found in data/anonymized/cleveland/")
    train, test, synthetic = pd.read_csv(TRAIN), pd.read_csv(test_path), pd.read_csv(path)
    summary = summarize_synthetic(synthetic_attacks(synthetic, train, test, cfg),
                                  synthetic, train, test, cfg)
    assert summary["exact_copies_test"] == 0     # test was never used to fit the generators
    assert 0.0 <= summary["mia_auc"] <= 1.0


# --- Attribute inference ----------------------------------------------------------------

def test_attribute_inference_learns_a_real_trend():
    # Diagnosis fully determined by age (> 50): the attack is right for everybody,
    # members and non-members alike (gap 0: a trend, not a leak).
    rng = np.random.default_rng(0)
    def people(n):
        df = pd.DataFrame({"age": rng.uniform(30, 70, n), "chol": rng.normal(250, 40, n)})
        df["num_bin"] = (df["age"] > 50).astype(int)
        return df
    train, test = people(200), people(100)
    result = attribute_inference_attack(train, train, test, ["age"], n_neighbors=5)
    assert result["acc_members"] > 0.95 and result["acc_non_members"] > 0.95
    assert abs(result["gap"]) < 0.05


def test_attribute_inference_detects_a_leak():
    # Diagnosis unrelated to the QIs, original data released, 1 neighbour: each member
    # finds their own record (accuracy 1); non-members are a coin toss (gap ~ 0.5).
    rng = np.random.default_rng(0)
    def people(n):
        return pd.DataFrame({"age": rng.uniform(30, 70, n), "chol": rng.normal(250, 40, n),
                             "num_bin": rng.integers(0, 2, n)})
    train, test = people(300), people(300)
    result = attribute_inference_attack(train, train, test, ["age", "chol"], n_neighbors=1)
    assert result["acc_members"] == 1.0
    assert 0.35 < result["acc_non_members"] < 0.65
    assert result["gap"] > 0.35


def test_homogeneous_groups():
    released = pd.DataFrame({"num_bin": [1, 1, 1, 0, 1, 0, 0, 0, 0, 0]})
    labels = np.array([0, 0, 0, 1, 1, 1, 2, 2, 2, 2])
    result = homogeneous_groups(released, labels)
    # Groups 0 (all 1) and 2 (all 0) are homogeneous: 2 of 3 groups, 7 of 10 people.
    assert result["pct_groups_homogeneous"] == pytest.approx(100 * 2 / 3)
    assert result["pct_people_homogeneous"] == pytest.approx(70.0)


# --- Pipeline (anonml-attack) on fake files in a temporary folder -----------------------

def test_attack_pipeline(tmp_outputs, tmp_path):
    from anonml.attacks.pipeline import run_attacks

    cfg = tmp_outputs
    rng = np.random.default_rng(0)

    def split(n, first_id):
        df = pd.DataFrame(rng.normal(size=(n, len(cfg["columns"]))), columns=cfg["columns"])
        df[["sex", "fbs"]] = rng.integers(0, 2, (n, 2))
        df["num_bin"] = rng.integers(0, 2, n)
        df.insert(0, "row_id", np.arange(first_id, first_id + n))
        return df

    processed = tmp_path / "processed" / cfg["name"]
    processed.mkdir(parents=True)
    train, test = split(30, 0), split(10, 100)
    train.to_csv(processed / "train.csv", index=False)
    test.to_csv(processed / "test.csv", index=False)

    # A microaggregated release (groups of 3 by row order) and a synthetic one.
    released_dir = tmp_path / "anonymized" / cfg["name"]
    released_dir.mkdir(parents=True)
    groups = np.arange(30) // 3
    micro = train.copy()
    for col in ["age", "trestbps", "chol"]:
        micro[col] = train[col].groupby(groups).transform("mean")
    for col in ["sex", "fbs"]:
        micro[col] = train[col].groupby(groups).transform(lambda s: s.mode().iloc[0])
    micro.to_csv(released_dir / "kmeans_k3.csv", index=False)
    split(20, 0).drop(columns="row_id").to_csv(released_dir / "tabpfn.csv", index=False)

    log = tmp_path / "experiments.csv"
    log.write_text(resolve_path("results/experiments.csv").read_text().splitlines()[0] + "\n")
    attack_cfg = {"released_dir": str(tmp_path / "anonymized"), "include_original": True,
                  "released": ["kmeans_k3", "tabpfn", "qwen_b"],   # qwen_b missing: skipped
                  "repetitions": 2, "n_neighbors": 3, "seed": 0,
                  "experiments_log": str(log)}

    # experiments_log = None (notebook): attacks run, nothing is logged.
    run_attacks({**attack_cfg, "experiments_log": None}, data_cfg=cfg)
    assert len(pd.read_csv(log)) == 0

    summary = run_attacks(attack_cfg, data_cfg=cfg)
    assert list(summary["released"]) == ["original", "kmeans_k3", "tabpfn"]
    assert summary.set_index("released").loc["original", "reid_rate"] == 1.0
    assert summary.set_index("released").loc["kmeans_k3", "max_risk"] <= 1 / 3 + 1e-12
    logged = pd.read_csv(log)
    assert list(logged["method"]) == ["original", "kmeans", "tabpfn"]
    assert logged["notes"].str.startswith("attack").all()
    tables = tmp_path / "tables" / cfg["name"] / "attacks"
    assert (tables / "attack_summary.csv").exists()
    assert (tables / "linkage_kmeans_k3.csv").exists()
    assert (tables / "membership_tabpfn.csv").exists()


def test_attack_plots_build(tmp_outputs):
    from anonml.attacks import plots

    rows = []
    for name in ["kmeans_k3", "kmeans_k5", "mdav_k3", "mdav_k5", "tabpfn", "qwen_a"]:
        rows.append({"released": name, "reid_rate": 0.2, "group_found_rate": 0.9,
                     "pct_people_homogeneous": 10.0, "mia_auc": 0.6, "mia_auc_std": 0.02,
                     "closer_to_train": 0.6, "closer_to_train_std": 0.02, "acc_members": 0.7,
                     "acc_non_members": 0.5, "baseline_non_members": 0.54})
    summary = pd.DataFrame(rows)
    distances = pd.DataFrame({"distance": [0.0, 1.0, 2.0, 3.0],
                              "member": [True, True, False, False]})
    for fig in (plots.plot_linkage_vs_k(summary), plots.plot_homogeneous_vs_k(summary),
                plots.plot_membership(summary), plots.plot_attribute_inference(summary),
                plots.plot_membership_distances([("tabpfn", distances)])):
        assert fig.axes
