"""Synthetic-data code with a dataset other than Cleveland (Ulianova-like), without a GPU.

The generators themselves (TabPFN, Qwen) are not run: a fake generator returns rows,
and the common part (columns, prompt text, post-processing, validation, metrics) is
checked with small invented data.
"""
from __future__ import annotations

import copy

import numpy as np
import pandas as pd
import pytest

from anonml.anonymization import synthetic
from anonml.attacks.membership import attack_columns
from anonml.config import load_config

ULIANOVA_CONFIG = "configs/ulianova/data.yaml"
ULIANOVA_GENERATED = ["age", "gender", "height", "weight", "ap_hi", "ap_lo", "cholesterol",
                      "gluc", "smoke", "alco", "active", "cardio"]


@pytest.fixture
def ulianova_cfg() -> dict:
    """A fresh copy of the real Ulianova data config (the raw file is not needed)."""
    return copy.deepcopy(load_config(ULIANOVA_CONFIG))


def fake_train(n: int, rng: np.random.Generator) -> pd.DataFrame:
    """n invented Ulianova-like train rows (row_id + the 12 processed columns)."""
    return pd.DataFrame({
        "row_id": np.arange(n),
        "age": rng.integers(30, 65, n),
        "gender": rng.integers(1, 3, n),
        "height": rng.integers(150, 190, n),
        "weight": rng.integers(50, 110, n).astype(float) + rng.choice([0.0, 0.5], n),
        "ap_hi": rng.integers(100, 160, n),
        "ap_lo": rng.integers(60, 100, n),
        "cholesterol": rng.integers(1, 4, n),
        "gluc": rng.integers(1, 4, n),
        "smoke": rng.integers(0, 2, n),
        "alco": rng.integers(0, 2, n),
        "active": rng.integers(0, 2, n),
        "cardio": rng.integers(0, 2, n),
    })


# --- Generated columns ------------------------------------------------------------------

def test_generated_columns_cleveland_unchanged(cfg):
    """Cleveland: exactly the 14 raw columns, in the same order as before (no num_bin)."""
    assert synthetic.generated_columns(cfg) == [
        "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
        "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num",
    ]
    assert synthetic.generated_columns(cfg) == cfg["columns"]


def test_generated_columns_ulianova(ulianova_cfg):
    """Ulianova: no id (direct identifier), cardio (already binary) is generated."""
    columns = synthetic.generated_columns(ulianova_cfg)
    assert columns == ULIANOVA_GENERATED
    assert "id" not in columns


def test_generated_columns_with_new_derived_column(ulianova_cfg):
    """A derived column with a new name is generated as it is after cleaning."""
    ulianova_cfg["derived"] = {"age_years": {"from": "age", "divide_by": 365.25, "floor": True}}
    assert synthetic.generated_columns(ulianova_cfg)[-1] == "age_years"


def test_attack_columns_match_generated_columns(cfg, ulianova_cfg):
    """membership.attack_columns keeps working with the new generated_columns."""
    assert attack_columns(cfg) == synthetic.generated_columns(cfg)
    assert attack_columns(ulianova_cfg) == ULIANOVA_GENERATED


# --- Prompt text ------------------------------------------------------------------------

def test_ulianova_descriptions_cover_generated_columns(ulianova_cfg):
    """One description per generated column, none for id."""
    descriptions = ulianova_cfg["llm"]["column_descriptions"]
    assert list(descriptions) == ULIANOVA_GENERATED
    text = synthetic.column_descriptions(ulianova_cfg)
    assert len(text.splitlines()) == 12
    assert "- id:" not in text
    assert "- gender: 1 = female, 2 = male" in text


def test_ulianova_prompts_have_no_id(ulianova_cfg):
    rng = np.random.default_rng(0)
    train = fake_train(30, rng)
    examples, ids = synthetic.select_example_rows(train, 10, 42)
    prompt_c = synthetic.build_prompt("c", ulianova_cfg, 5)
    prompt_a = synthetic.build_prompt("a", ulianova_cfg, 5, examples)
    for prompt in (prompt_c, prompt_a):
        assert "Cardiovascular Disease dataset" in prompt
        assert "id is" not in prompt and "row_id" not in prompt
        assert "cardio is <value>" in prompt
    assert prompt_a.startswith(prompt_c)
    assert len(ids) == 10


def test_text_round_trip_ulianova(ulianova_cfg):
    """A row written as text (prompt / LoRA format) is read back with the same values."""
    columns = synthetic.generated_columns(ulianova_cfg)
    train = fake_train(5, np.random.default_rng(1))
    text = "\n".join(synthetic.row_to_text(row, columns) for _, row in train.iterrows())
    rows, unreadable = synthetic.parse_rows(text + "\nnot a patient", columns)
    assert unreadable == 1
    assert pd.DataFrame(rows).astype(float).equals(train[columns].astype(float))
    assert synthetic.lora_text(train.iloc[0], columns).startswith(synthetic.LORA_PREFIX)


# --- Batches ------------------------------------------------------------------------------

def counting_generator(columns, calls):
    """Fake generator: resamples train rows with the given seed and counts its calls."""
    def generate(train, data_cfg, n_samples, seed, **params):
        calls.append((n_samples, seed))
        rows = train[columns].sample(n_samples, replace=True, random_state=seed)
        return rows.astype(float).reset_index(drop=True)
    return generate


@pytest.fixture
def batch_setup(ulianova_cfg, tmp_path):
    """Ulianova config with outputs in tmp_path and a written train.csv (its SHA is checked)."""
    ulianova_cfg["output"] = {"processed_dir": str(tmp_path / "processed"),
                              "figures_dir": str(tmp_path / "figures"),
                              "tables_dir": str(tmp_path / "tables")}
    train = fake_train(80, np.random.default_rng(3))
    folder = tmp_path / "processed" / ulianova_cfg["name"]
    folder.mkdir(parents=True)
    train.to_csv(folder / "train.csv", index=False)
    return ulianova_cfg, train, tmp_path / "batches"


def test_batch_zero_equals_single_run(batch_setup):
    cfg, train, batch_dir = batch_setup
    columns = synthetic.generated_columns(cfg)
    single, _ = synthetic.generate_valid_rows(counting_generator(columns, []), train, cfg, 10, 42)
    rows, stats = synthetic.generate_in_batches(counting_generator(columns, []), train, cfg,
                                                25, 42, 10, batch_dir, "fake")
    assert len(rows) == 25 and stats["n_batches"] == 3 and stats["reused_batches"] == 0
    assert rows.head(10).equals(single)                      # batch 0 = the single run
    assert sorted(p.name for p in batch_dir.iterdir()) == [
        "fake_batch0.csv", "fake_batch0.json", "fake_batch1.csv", "fake_batch1.json",
        "fake_batch2.csv", "fake_batch2.json"]


def test_batches_are_reused_and_extended(batch_setup):
    cfg, train, batch_dir = batch_setup
    columns = synthetic.generated_columns(cfg)
    first_calls, second_calls = [], []
    first, _ = synthetic.generate_in_batches(counting_generator(columns, first_calls), train,
                                             cfg, 20, 42, 10, batch_dir, "fake")
    # Same settings, more rows: the 2 saved batches are read back, only batch 2 is generated.
    more, stats = synthetic.generate_in_batches(counting_generator(columns, second_calls), train,
                                                cfg, 30, 42, 10, batch_dir, "fake")
    assert [seed for _, seed in first_calls] == [42, 52]
    assert second_calls == [(10, 62)]
    assert stats["reused_batches"] == 2
    assert more.head(20).equals(first)


def test_batches_regenerated_when_settings_change(batch_setup):
    cfg, train, batch_dir = batch_setup
    columns = synthetic.generated_columns(cfg)
    synthetic.generate_in_batches(counting_generator(columns, []), train, cfg, 10, 42, 10,
                                  batch_dir, "fake", t=1.0)
    calls = []
    _, stats = synthetic.generate_in_batches(counting_generator(columns, calls), train, cfg,
                                             10, 42, 10, batch_dir, "fake", t=0.5)
    assert calls == [(10, 42)] and stats["reused_batches"] == 0


# --- Common part of the pipeline without num ---------------------------------------------

def test_valid_rows_metrics_without_num(ulianova_cfg):
    """generate_valid_rows, add_num_bin, privacy and utility metrics work on Ulianova columns."""
    rng = np.random.default_rng(2)
    train = fake_train(60, rng)
    columns = synthetic.generated_columns(ulianova_cfg)

    def fake_generator(train, data_cfg, n_samples, seed, **params):
        rows = train[columns].sample(n_samples, replace=True, random_state=seed)
        rows = rows.astype(float).reset_index(drop=True)
        rows["weight"] += 0.123          # rounded back to 1 decimal by postprocess
        if seed == 7:                    # first attempt only (attempt i uses seed + i)
            rows.loc[0, "gender"] = 3    # unknown code -> discarded, generated again
        return rows

    rows, stats = synthetic.generate_valid_rows(fake_generator, train, ulianova_cfg, 20, 7)
    assert len(rows) == 20 and stats["n_discarded"] == 1 and stats["attempts"] == 2
    assert list(rows.columns) == columns
    assert (rows["weight"] * 10 % 1 == 0).all()

    same = synthetic.add_num_bin(rows, ulianova_cfg)        # binarize disabled: unchanged
    assert same.equals(rows)

    privacy = synthetic.privacy_metrics(rows, train, ulianova_cfg)
    assert privacy["n_synthetic"] == 20
    assert 0 <= privacy["exact_copies"] <= 20
    utility = synthetic.utility_metrics(rows, train, ulianova_cfg)
    assert set(utility["numeric"]["column"]) == set(ulianova_cfg["numeric"])
    assert "cardio" in set(utility["categorical"]["column"])
