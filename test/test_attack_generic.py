"""Tests for the dataset-independent parts of the privacy attacks.

The attacks must work for any data config, not only Cleveland. These tests use a
minimal Ulianova-like config (QIs age, gender, height, weight; binary target cardio,
no `num`, no binarization) and small invented tables, so they never need
data/raw/cardio_train.csv. They also check that the block-by-block linkage attack
gives exactly the same result as the previous full-matrix version.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from anonml.anonymization.base import fit_scaler, scale
from anonml.attacks import plots
from anonml.attacks.attribute_inference import attribute_inference_attack, homogeneous_groups
from anonml.attacks.linkage import linkage_attack
from anonml.attacks.membership import attack_columns, synthetic_attacks
from anonml.attacks.risk_metrics import check_groups, qi_types, reconstruct_groups
from anonml.config import processed_columns


@pytest.fixture
def ulianova_cfg(tmp_path) -> dict:
    """Minimal Ulianova-like data config with every output folder in tmp_path."""
    return {
        "name": "ulianova_tiny",
        "raw_file": str(tmp_path / "not_used.csv"),
        "columns": ["id", "age", "gender", "height", "weight", "ap_hi", "cardio"],
        "target": "cardio",
        "binarize_target": {"enabled": False},     # cardio is already 0/1
        "drop_identifiers": ["id"],
        "quasi_identifiers": ["age", "gender", "height", "weight"],
        "sensitive": ["cardio"],
        "numeric": ["age", "height", "weight", "ap_hi"],
        "categorical": ["gender"],
        "missing_strategy": {},
        "split": {"train": 0.70, "val": 0.15, "test": 0.15},
        "seed": 0,
        "output": {
            "processed_dir": str(tmp_path / "processed"),
            "figures_dir": str(tmp_path / "figures"),
            "tables_dir": str(tmp_path / "tables"),
        },
    }


def fake_split(cfg: dict, n: int, first_id: int, rng: np.random.Generator) -> pd.DataFrame:
    """n invented people with the processed columns (row_id + processed_columns)."""
    df = pd.DataFrame({
        "age": rng.integers(40, 65, n).astype(float),
        "gender": rng.integers(1, 3, n),              # 1 = woman, 2 = man
        "height": rng.normal(165, 8, n).round(),
        "weight": rng.normal(75, 12, n).round(),
        "ap_hi": rng.normal(125, 15, n).round(),
        "cardio": rng.integers(0, 2, n),
    })
    df.insert(0, "row_id", np.arange(first_id, first_id + n))
    return df[["row_id"] + processed_columns(cfg)]


def microaggregate(df: pd.DataFrame, groups: np.ndarray, numeric_qi, categorical_qi):
    """Numeric QIs -> group mean, categorical QIs -> group mode (like kmeans/mdav)."""
    out = df.copy()
    for col in numeric_qi:
        out[col] = df[col].groupby(groups).transform("mean")
    for col in categorical_qi:
        out[col] = df[col].groupby(groups).transform(lambda s: s.mode().iloc[0])
    return out


# --- Linkage: blocks give exactly the same result as the full matrix ------------------

def linkage_full_matrix(original, released, qi, id_col="row_id", tol=1e-9) -> pd.DataFrame:
    """Copy of the previous linkage_attack (whole n x n distance matrix), as reference."""
    X_orig = original[qi].to_numpy(dtype=float)
    X_rel = released[qi].to_numpy(dtype=float)
    mean, std = fit_scaler(X_orig)
    Z_orig, Z_rel = scale(X_orig, mean, std), scale(X_rel, mean, std)
    D = np.sqrt(((Z_orig[:, None, :] - Z_rel[None, :, :]) ** 2).sum(axis=2))
    min_dist = D.min(axis=1)
    candidates = D <= min_dist[:, None] + tol
    n_candidates = candidates.sum(axis=1)
    position = {rid: j for j, rid in enumerate(released[id_col].to_numpy())}
    own = np.array([position[rid] for rid in original[id_col].to_numpy()])
    found = candidates[np.arange(len(original)), own]
    return pd.DataFrame({
        id_col: original[id_col].to_numpy(),
        "n_candidates": n_candidates,
        "found": found,
        "p_reid": found / n_candidates,
        "min_distance": min_dist,
    })


def tied_people(n: int, seed: int) -> pd.DataFrame:
    """People with many ties: rounded QIs from few values, plus exact duplicates."""
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({
        "age": rng.integers(50, 54, n).astype(float),
        "gender": rng.integers(1, 3, n),
        "height": rng.choice([160.0, 170.0, 180.0], n),
        "weight": rng.normal(75, 10, n).round(-1),
    })
    df.iloc[n // 2:n // 2 + 5] = df.iloc[0]          # 5 exact copies of the first person
    df.insert(0, "row_id", rng.permutation(n) + 100)
    return df


@pytest.mark.parametrize("block_size", [1, 2, 7, 36, 37, 500])
def test_linkage_blocks_identical_to_full_matrix(block_size):
    qi = ["age", "gender", "height", "weight"]
    original = tied_people(37, seed=0)
    groups = np.arange(37) // 3
    micro = microaggregate(original, groups, ["age", "height", "weight"], ["gender"])
    # Shuffle the released rows so that the row order is not the same as in original.
    for released in (original, micro, micro.sample(frac=1, random_state=1)):
        expected = linkage_full_matrix(original, released, qi)
        result = linkage_attack(original, released, qi, block_size=block_size)
        pd.testing.assert_frame_equal(result, expected, check_exact=True)


def test_linkage_blocks_identical_with_continuous_values():
    rng = np.random.default_rng(3)
    qi = ["a", "b", "c"]
    original = pd.DataFrame(rng.normal(size=(53, 3)), columns=qi)
    original.insert(0, "row_id", np.arange(53))
    released = original.sample(frac=1, random_state=0).copy()
    released[qi] = released[qi] + rng.normal(scale=0.3, size=(53, 3))
    expected = linkage_full_matrix(original, released, qi)
    for block_size in (1, 10, 52, 53, 100):
        result = linkage_attack(original, released, qi, block_size=block_size)
        pd.testing.assert_frame_equal(result, expected, check_exact=True)


# --- Group reconstruction with the Ulianova QIs ---------------------------------------

def test_qi_types(ulianova_cfg, cfg):
    assert qi_types(ulianova_cfg) == (["age", "height", "weight"], ["gender"])
    assert qi_types(cfg) == (["age", "trestbps", "chol"], ["sex", "fbs"])   # Cleveland


def test_reconstruct_groups_ulianova(ulianova_cfg):
    people = pd.DataFrame({
        "row_id": range(6),
        "age": [50.0, 52.0, 54.0, 60.0, 61.0, 62.0],
        "gender": [1, 1, 2, 2, 2, 1],
        "height": [160.0, 162.0, 158.0, 175.0, 180.0, 170.0],
        "weight": [60.0, 65.0, 70.0, 80.0, 90.0, 85.0],
    })
    numeric_qi, categorical_qi = qi_types(ulianova_cfg)
    released = microaggregate(people, np.array([0, 0, 0, 1, 1, 1]), numeric_qi, categorical_qi)
    labels = reconstruct_groups(released, numeric_qi)
    assert list(labels) == [0, 0, 0, 1, 1, 1]
    check_groups(released, labels, categorical_qi, k=3, expected_groups=2)   # no error

    # Two groups with the same means but different gender modes: detected as merged.
    released[numeric_qi] = 50.0
    with pytest.raises(ValueError, match="gender"):
        check_groups(released, reconstruct_groups(released, numeric_qi), categorical_qi)

    # The pipeline groups on numeric + categorical QIs: those two groups stay apart.
    labels = reconstruct_groups(released, numeric_qi + categorical_qi)
    assert len(set(labels)) == 2
    check_groups(released, labels, categorical_qi, k=3)   # no error


def test_reconstruct_groups_all_qis_same_labels_as_numeric_when_consistent(ulianova_cfg):
    """With constant categorical QIs per group (Cleveland case) the labels do not change."""
    people = pd.DataFrame({
        "row_id": range(9),
        "age": [50.0, 52.0, 54.0, 30.0, 31.0, 32.0, 70.0, 71.0, 72.0],
        "gender": [2, 2, 1, 1, 1, 2, 2, 1, 1],
        "height": [160.0, 162.0, 158.0, 175.0, 180.0, 170.0, 165.0, 166.0, 167.0],
        "weight": [60.0, 65.0, 70.0, 80.0, 90.0, 85.0, 75.0, 76.0, 77.0],
    })
    numeric_qi, categorical_qi = qi_types(ulianova_cfg)
    released = microaggregate(people, np.array([0, 0, 0, 1, 1, 1, 2, 2, 2]),
                              numeric_qi, categorical_qi)
    assert np.array_equal(reconstruct_groups(released, numeric_qi),
                          reconstruct_groups(released, numeric_qi + categorical_qi))


# --- Attribute inference and homogeneous groups on cardio -----------------------------

def test_attribute_inference_on_cardio():
    rng = np.random.default_rng(0)

    def people(n):
        df = pd.DataFrame({"age": rng.uniform(40, 65, n), "weight": rng.normal(75, 12, n)})
        df["cardio"] = (df["age"] > 52).astype(int)
        return df

    train, test = people(200), people(100)
    result = attribute_inference_attack(train, train, test, ["age"], target="cardio")
    assert result["acc_members"] > 0.95 and result["acc_non_members"] > 0.95
    released = pd.DataFrame({"cardio": [1, 1, 0, 1]})
    groups = homogeneous_groups(released, np.array([0, 0, 1, 1]), target="cardio")
    assert groups["pct_groups_homogeneous"] == pytest.approx(50.0)


# --- Columns of the synthetic checks ----------------------------------------------------

def test_attack_columns(ulianova_cfg, cfg):
    # Ulianova: the dropped identifier `id` is never compared.
    assert attack_columns(ulianova_cfg) == ["age", "gender", "height", "weight", "ap_hi",
                                            "cardio"]
    # Cleveland: the 14 original columns, as before (num_bin is not generated).
    assert attack_columns(cfg) == list(cfg["columns"])


def test_synthetic_attacks_without_id_column(ulianova_cfg):
    rng = np.random.default_rng(0)
    train, test = fake_split(ulianova_cfg, 60, 0, rng), fake_split(ulianova_cfg, 20, 100, rng)
    synthetic = train.drop(columns="row_id")          # a generator that copies train
    per_rep = synthetic_attacks(synthetic, train, test, ulianova_cfg, repetitions=2, seed=0)
    assert (per_rep["mia_auc"] == 1.0).all()


# --- Pipeline end to end with only microaggregated releases ------------------------------

def test_attack_pipeline_ulianova_without_synthetic(ulianova_cfg, tmp_path):
    from anonml.attacks.pipeline import run_attacks

    cfg = ulianova_cfg
    rng = np.random.default_rng(0)
    processed = tmp_path / "processed" / cfg["name"]
    processed.mkdir(parents=True)
    train, test = fake_split(cfg, 30, 0, rng), fake_split(cfg, 12, 100, rng)
    train.to_csv(processed / "train.csv", index=False)
    test.to_csv(processed / "test.csv", index=False)

    released_dir = tmp_path / "anonymized" / cfg["name"]
    released_dir.mkdir(parents=True)
    numeric_qi, categorical_qi = qi_types(cfg)
    order = train.sort_values(["age", "height"]).index.to_numpy()   # neighbours together
    groups = np.empty(30, dtype=int)
    groups[order] = np.arange(30) // 3
    micro = microaggregate(train, groups, numeric_qi, categorical_qi)
    micro.to_csv(released_dir / "kmeans_k3.csv", index=False)
    micro.to_csv(released_dir / "mdav_k3.csv", index=False)

    attack_cfg = {"released_dir": str(tmp_path / "anonymized"), "include_original": True,
                  "released": ["kmeans_k3", "kmeans_k5", "mdav_k3"],   # kmeans_k5 missing
                  "repetitions": 2, "n_neighbors": 3, "seed": 0, "experiments_log": None}
    summary = run_attacks(attack_cfg, data_cfg=cfg)

    assert list(summary["released"]) == ["original", "kmeans_k3", "mdav_k3"]
    rows = summary.set_index("released")
    assert rows.loc["kmeans_k3", "max_risk"] <= 1 / 3 + 1e-12
    assert rows.loc["kmeans_k3", "n_groups"] == 10
    assert 0.0 <= rows.loc["mdav_k3", "pct_people_homogeneous"] <= 100.0
    assert "mia_auc" not in summary.columns                  # no synthetic release
    tables = tmp_path / "tables" / cfg["name"] / "attacks"
    assert (tables / "attack_summary.csv").exists()
    assert (tables / "linkage_mdav_k3.csv").exists()
    assert not list(tables.glob("membership_*.csv"))


# --- Plots: titles from the config ------------------------------------------------------

def attribute_summary(gap_se: float = 0.0797) -> pd.DataFrame:
    return pd.DataFrame({"released": ["original", "kmeans_k3"], "reid_rate": [1.0, 0.2],
                         "group_found_rate": [1.0, 0.9], "acc_members": [0.7, 0.7],
                         "acc_non_members": [0.5, 0.5], "baseline_non_members": [0.54, 0.54],
                         "gap_se": [gap_se, gap_se]})


def test_attribute_plot_titles_cleveland_unchanged(cfg):
    old_title = "Attribute inference of the diagnosis (num_bin) from the 5 QIs"
    old_note = ("Gap members - non-members = leak about the people in the release; "
                "std. error of the gap ≈ 8 points (only 46 test people)")
    for fig in (plots.plot_attribute_inference(attribute_summary()),
                plots.plot_attribute_inference(attribute_summary(), cfg, n_test=46)):
        assert fig.axes[0].get_title() == old_title
        assert fig._suptitle.get_text() == old_note


def test_attribute_plot_titles_ulianova(ulianova_cfg):
    fig = plots.plot_attribute_inference(attribute_summary(0.012), ulianova_cfg, n_test=1500)
    assert fig.axes[0].get_title() == "Attribute inference of the diagnosis (cardio) from the 4 QIs"
    assert "≈ 1 points (only 1500 test people)" in fig._suptitle.get_text()


def test_linkage_plot_note_uses_original_row():
    summary = attribute_summary()
    summary.loc[0, "reid_rate"] = 0.87
    fig = plots.plot_linkage_vs_k(summary)
    assert fig._suptitle.get_text() == "Original data (no anonymization): 87 % re-identified"


def test_membership_plot_without_synthetic_release():
    with pytest.raises(ValueError, match="No synthetic release"):
        plots.plot_membership(attribute_summary())
