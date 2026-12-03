"""Tests for the config and for loading/validating the raw file."""
from __future__ import annotations

import numpy as np
import pytest

from anonml.config import load_config, validate_data_config
from anonml.data import file_sha256, load_raw, validate_raw

# --- Config -------------------------------------------------------------------


def test_real_config_is_valid(cfg):
    validate_data_config(cfg)  # raises if something is inconsistent


def test_placeholder_in_config_is_rejected(tmp_path):
    bad = tmp_path / "bad.yaml"
    bad.write_text("target: <<FILL: column to predict>>\n", encoding="utf-8")
    with pytest.raises(ValueError, match="placeholder"):
        load_config(bad)


def test_column_cannot_be_numeric_and_categorical(tiny_cfg):
    tiny_cfg["categorical"] = ["sex", "age"]
    with pytest.raises(ValueError, match="numeric AND categorical"):
        validate_data_config(tiny_cfg)


@pytest.mark.parametrize("role", ["numeric", "categorical"])
@pytest.mark.parametrize("derived", [False, True])
def test_target_columns_cannot_be_predictors(tiny_cfg, role, derived):
    tiny_cfg["columns"][-1] = tiny_cfg["target"] = "diagnosis"
    tiny_cfg["sensitive"] = ["diagnosis"]
    tiny_cfg["binarize_target"]["new_name"] = "has_disease"
    target = tiny_cfg["binarize_target"]["new_name"] if derived else tiny_cfg["target"]
    tiny_cfg[role].append(target)

    with pytest.raises(ValueError, match=rf"'{role}'.*target.*{target}"):
        validate_data_config(tiny_cfg)


def test_every_feature_needs_a_type(tiny_cfg):
    tiny_cfg["numeric"] = ["age"]  # trestbps forgotten
    with pytest.raises(ValueError, match="without a type"):
        validate_data_config(tiny_cfg)


def test_split_fractions_must_sum_to_one(tiny_cfg):
    tiny_cfg["split"] = {"train": 0.7, "val": 0.2, "test": 0.2}
    with pytest.raises(ValueError, match="sum to 1"):
        validate_data_config(tiny_cfg)


# --- Real file ----------------------------------------------------------------


def test_real_file_matches_data_readme(raw_df, cfg):
    """303 rows, 14 columns, ca 4 missing, thal 2 missing, same SHA-256."""
    report = validate_raw(raw_df, cfg)
    assert raw_df.shape == (303, 14)
    assert report["missing_per_column"] == {"ca": 4, "thal": 2}
    assert report["sha256"] == cfg["expected"]["sha256"]
    assert raw_df["num"].value_counts().sort_index().tolist() == [164, 55, 36, 35, 13]


# --- Synthetic files ----------------------------------------------------------


def test_question_mark_is_read_as_missing(tiny_cfg):
    df = load_raw(tiny_cfg)
    assert list(df.columns) == tiny_cfg["columns"]
    assert df["trestbps"].isna().sum() == 1
    assert np.isnan(df.loc[1, "trestbps"])


def test_missing_file_gives_clear_error(tiny_cfg):
    tiny_cfg["raw_file"] = tiny_cfg["raw_file"] + ".nope"
    with pytest.raises(FileNotFoundError, match="data/README.md"):
        load_raw(tiny_cfg)


def test_wrong_sha256_is_detected(tiny_cfg):
    tiny_cfg["expected"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="SHA-256"):
        validate_raw(load_raw(tiny_cfg), tiny_cfg)


def test_correct_sha256_passes(tiny_cfg):
    tiny_cfg["expected"]["sha256"] = file_sha256(tiny_cfg["raw_file"])
    validate_raw(load_raw(tiny_cfg), tiny_cfg)


def test_wrong_row_count_is_detected(tiny_cfg):
    tiny_cfg["expected"]["rows"] = 7
    with pytest.raises(ValueError, match="rows"):
        validate_raw(load_raw(tiny_cfg), tiny_cfg)


def test_invalid_code_is_detected(tiny_cfg):
    tiny_cfg["allowed_values"]["num"] = [0, 1, 2]  # the file also has num = 3
    with pytest.raises(ValueError, match="num"):
        validate_raw(load_raw(tiny_cfg), tiny_cfg)
