"""Utility comparison on a small invented dataset WITHOUT num (Ulianova-like config).

The target `cardio` is already 0/1 (no binarization), `id` is a dropped identifier
and only microaggregated releases exist (no synthetic files).
"""

import numpy as np
import pandas as pd
import pytest

from anonml.config import load_config
from anonml.prediction.models import features
from anonml.utility import downstream
from anonml.utility.bootstrap import paired_auc_interval, save_interval_plot

RELEASES = ["kmeans_k3", "mdav_k3"]


@pytest.fixture
def toy(tmp_path):
    """Minimal config + processed splits + two microaggregated releases in tmp_path."""
    cfg = {
        "name": "toy",
        "columns": ["id", "age", "ap_hi", "gender", "cholesterol", "cardio"],
        "allowed_values": {"gender": [1, 2], "cholesterol": [1, 2, 3], "cardio": [0, 1]},
        "target": "cardio",
        "binarize_target": {"enabled": False},
        "drop_identifiers": ["id"],
        "quasi_identifiers": ["age", "gender"],
        "numeric": ["age", "ap_hi"],
        "categorical": ["gender", "cholesterol"],
        "output": {
            "processed_dir": str(tmp_path / "processed"),
            "tables_dir": str(tmp_path / "tables"),
            "figures_dir": str(tmp_path / "figures"),
        },
    }
    rng = np.random.default_rng(0)
    n = 100
    frame = pd.DataFrame(
        {
            "age": rng.integers(40, 65, n),
            "ap_hi": rng.integers(100, 180, n),
            "gender": rng.choice([1, 2], n),
            "cholesterol": rng.choice([1, 2, 3], n),
        },
        index=pd.Index(1000 + np.arange(n), name="row_id"),
    )
    frame["cardio"] = (frame["ap_hi"] + rng.normal(0, 20, n) > 140).astype(int)
    frame.loc[frame.index[::10], "cardio"] = [0, 1] * 5  # every split surely has both classes
    processed = tmp_path / "processed" / "toy"
    released = tmp_path / "anonymized" / "toy"
    processed.mkdir(parents=True)
    released.mkdir(parents=True)
    train = frame.iloc[:60]
    for name, part in zip(
        ("train", "val", "test"), (train, frame.iloc[60:80], frame.iloc[80:]), strict=True
    ):
        part.to_csv(processed / f"{name}.csv")
    for name in RELEASES:
        # Only the quasi-identifiers change; rows are shuffled to test alignment by row_id.
        anonymized = train.assign(age=train["age"] // 5 * 5, gender=1).iloc[::-1]
        anonymized.to_csv(released / f"{name}.csv")
    settings = load_config("configs/prediction.yaml")
    settings["models"]["forest"]["n_estimators"] = 5
    settings["bootstrap"]["n_repeats"] = 20
    settings["releases"] = RELEASES
    settings["released_dir"] = str(tmp_path / "anonymized")
    return cfg, settings


def test_default_release_list_is_unchanged():
    assert downstream.DEFAULT_RELEASES == [
        "kmeans_k3", "kmeans_k5", "kmeans_k10", "mdav_k3", "mdav_k5", "mdav_k10",
        "tabpfn", "qwen_a", "qwen_b", "qwen_c",
    ]
    assert downstream.parse_release("mdav_k10") == ("mdav", 10)
    assert downstream.parse_release("qwen_a") == ("synthetic", None)


def test_load_batch_without_num_or_synthetic(toy):
    cfg, settings = toy
    splits, releases = downstream.load_batch(cfg, RELEASES, settings["released_dir"])
    assert [len(splits[name]) for name in ("train", "val", "test")] == [60, 20, 20]
    assert list(releases) == ["original", *RELEASES]
    assert releases["mdav_k3"][:2] == ("mdav", 3)
    assert "num" not in splits["train"] and "id" not in splits["train"]
    assert not {"cardio", "id"}.intersection(features(splits["train"], cfg))


def test_load_batch_rejects_single_class_and_overlap(toy, tmp_path):
    cfg, settings = toy
    path = tmp_path / "processed" / "toy" / "val.csv"
    val = pd.read_csv(path)
    val.assign(cardio=0).to_csv(path, index=False)
    with pytest.raises(ValueError, match="missing class"):
        downstream.load_batch(cfg, RELEASES, settings["released_dir"])
    train = pd.read_csv(tmp_path / "processed" / "toy" / "train.csv")
    val.assign(row_id=train["row_id"].iloc[:20]).to_csv(path, index=False)
    with pytest.raises(ValueError, match="overlapping"):
        downstream.load_batch(cfg, RELEASES, settings["released_dir"])


def test_run_comparison_end_to_end(toy):
    cfg, settings = toy
    audit, test, plot = downstream.run_comparison(cfg, settings)
    assert list(audit.scenario) == ["original", *RELEASES]
    assert len(test) == 9 and set(test.n_test) == {20} and plot.is_file()
    assert (test[["tn", "fp", "fn", "tp"]].sum(axis=1) == 20).all()
    # Intervals only for anonymized logistic/forest rows (dummy and original stay blank).
    has_ci = test.delta_auc_ci_low.notna()
    assert has_ci.sum() == 4
    assert set(test[has_ci].model) == {"logistic", "forest"}
    assert (test.loc[has_ci, "delta_auc_ci_low"] <= test.loc[has_ci, "delta_auc_ci_high"]).all()
    assert downstream.save_microaggregation_bars(test, cfg).is_file()
    assert save_interval_plot(test, cfg).is_file()


def tradeoff_inputs():
    """Tiny test_comparison and attack_summary tables (2 releases + 1 synthetic)."""
    auc = {"original": (0.80, 0.81), "kmeans_k3": (0.79, 0.82), "mdav_k3": (0.80, 0.78),
           "tabpfn": (0.75, 0.70)}
    family = {"original": ("original", None), "kmeans_k3": ("kmeans", 3),
              "mdav_k3": ("mdav", 3), "tabpfn": ("synthetic", None)}
    rows = []
    for scenario, (logistic, forest) in auc.items():
        for model, value in (("dummy", 0.5), ("logistic", logistic), ("forest", forest)):
            delta = value - (0.5 if model == "dummy" else auc["original"][model == "forest"])
            ci = (np.nan, np.nan) if scenario == "original" or model == "dummy" else (
                delta - 0.01, delta + 0.02)
            rows.append({"scenario": scenario, "family": family[scenario][0],
                         "k": family[scenario][1], "n_train": 60, "model": model,
                         "n_test": 20, "roc_auc": value, "delta_roc_auc": delta,
                         "delta_auc_ci_low": ci[0], "delta_auc_ci_high": ci[1]})
    attacks = pd.DataFrame({
        "released": ["original", "kmeans_k3", "mdav_k3", "tabpfn"],
        "n_targets": [60.0, 60.0, 60.0, np.nan],
        "reid_rate": [0.9, 0.2, 0.3, np.nan],
        "mia_auc": [np.nan, np.nan, np.nan, 0.51],
    })
    return pd.DataFrame(rows), attacks


def test_privacy_utility_table_signs_and_exclusions():
    test, attacks = tradeoff_inputs()
    table = downstream.privacy_utility_table(test, attacks).set_index(["scenario", "model"])
    assert set(table.index.get_level_values("model")) == {"logistic", "forest"}  # no dummy
    # Loss = original AUC - scenario AUC, unrounded; negative = the release ranked better.
    assert table.loc[("kmeans_k3", "logistic"), "auc_loss"] == pytest.approx(0.01, abs=1e-12)
    assert table.loc[("kmeans_k3", "forest"), "auc_loss"] == pytest.approx(-0.01, abs=1e-12)
    assert table.loc[("original", "forest"), "auc_loss"] == 0
    # The interval of the loss is the interval of the delta with the sign flipped.
    row = table.loc[("mdav_k3", "forest")]
    assert row.loss_ci_low == pytest.approx(row.auc_loss - 0.02)
    assert row.loss_ci_high == pytest.approx(row.auc_loss + 0.01)
    assert table.loc[("mdav_k3", "forest"), "reid_rate"] == 0.3
    # Synthetic releases have no linkage risk: kept for the table, never comparable.
    synthetic = table.loc[("tabpfn", "logistic")]
    assert not synthetic.comparable and "row_id" in synthetic.excluded_reason
    assert synthetic.mia_auc == 0.51
    assert table.loc[["original", "kmeans_k3", "mdav_k3"], "comparable"].all()


def test_privacy_utility_table_flags_missing_or_other_attack():
    test, attacks = tradeoff_inputs()
    table = downstream.privacy_utility_table(test, attacks[attacks.released != "mdav_k3"])
    mdav = table[table.scenario == "mdav_k3"]
    assert not mdav.comparable.any() and mdav.excluded_reason.str.contains("no attack").all()
    other = attacks.assign(n_targets=[60.0, 59.0, 60.0, np.nan])   # kmeans attacked on 59 people
    kmeans = downstream.privacy_utility_table(test, other).query("scenario == 'kmeans_k3'")
    assert not kmeans.comparable.any() and kmeans.excluded_reason.str.contains("people").all()


def test_exploratory_spearman_needs_enough_varied_points():
    test, attacks = tradeoff_inputs()
    table = downstream.privacy_utility_table(test, attacks)
    assert downstream.exploratory_spearman(table, "logistic") is None   # only 2 releases
    table = pd.DataFrame({"model": "forest", "comparable": True, "scenario": list("abcde"),
                          "reid_rate": [0.1, 0.2, 0.3, 0.4, 0.5],
                          "auc_loss": [0.05, 0.04, 0.03, 0.02, 0.01]})
    result = downstream.exploratory_spearman(table, "forest")
    assert result == {"rho": pytest.approx(-1.0), "n": 5}
    flat = table.assign(auc_loss=0.0)                       # no variety in the loss
    assert downstream.exploratory_spearman(flat, "forest") is None


def test_privacy_utility_plot_from_saved_attack_summary(toy):
    cfg, settings = toy
    _, test, _ = downstream.run_comparison(cfg, settings)
    attacks_dir = downstream.output_dirs(cfg)["tables"] / "attacks"
    attacks_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame({"released": ["original", *RELEASES], "n_targets": [60.0] * 3,
                  "reid_rate": [0.9, 0.2, 0.3]}).to_csv(attacks_dir / "attack_summary.csv",
                                                       index=False)
    table = downstream.privacy_utility_table(test, downstream.load_attack_summary(cfg))
    assert table.comparable.all() and len(table) == 6
    assert downstream.save_privacy_utility_plot(table, cfg).is_file()


def test_paired_interval_with_other_label_name():
    original = pd.DataFrame({"cardio": [0, 1, 0, 1], "score": [0.2, 0.8, 0.3, 0.6]})
    scenario = original.assign(score=[0.4, 0.5, 0.6, 0.7])
    renamed = paired_auc_interval(
        original, scenario, n_repeats=50, seed=1, label="cardio"
    )
    default = paired_auc_interval(
        original.rename(columns={"cardio": "num_bin"}),
        scenario.rename(columns={"cardio": "num_bin"}),
        n_repeats=50,
        seed=1,
    )
    assert renamed == default  # the label name does not change the random draws
