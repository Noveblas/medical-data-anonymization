"""Tests for the dataset-generic config helpers and the new optional config keys.

The Ulianova-like config below is a plain dict: no file is read, so these tests
do not need data/raw/cardio_train.csv.
"""
from __future__ import annotations

import pytest

from anonml.config import (
    DROP_IF_OPERATORS,
    binary_target,
    processed_columns,
    validate_data_config,
)
from anonml.data.preprocessing import DROP_IF_OPS

ULIANOVA_COLUMNS = ["id", "age", "gender", "height", "weight", "ap_hi", "ap_lo",
                    "cholesterol", "gluc", "smoke", "alco", "active", "cardio"]


def ulianova_like_cfg() -> dict:
    """Config with the same structure as the Ulianova one (target already binary, id dropped)."""
    return {
        "name": "ulianova_test",
        "raw_file": "data/raw/cardio_train.csv",
        "columns": list(ULIANOVA_COLUMNS),
        "header": 0,
        "separator": ";",
        "target": "cardio",
        "binarize_target": {"enabled": False},
        "drop_identifiers": ["id"],
        "derived": {"age": {"from": "age", "divide_by": 365.25, "floor": True}},
        "valid_ranges": {"ap_hi": [80, 250], "ap_lo": [40, 160],
                         "height": [120, 220], "weight": [30, 200]},
        "drop_if": [["ap_lo", ">", "ap_hi"]],
        "subsample": {"n": 10000, "seed": 42, "stratify": "cardio"},
        "quasi_identifiers": ["age", "gender", "height", "weight"],
        "sensitive": ["cardio"],
        "numeric": ["age", "height", "weight", "ap_hi", "ap_lo"],
        "categorical": ["gender", "cholesterol", "gluc", "smoke", "alco", "active"],
        "missing_strategy": {},
        "split": {"train": 0.70, "val": 0.15, "test": 0.15},
        "stratify": "cardio",
        "seed": 42,
        "output": {"processed_dir": "data/processed"},
    }


# --- binary_target and processed_columns ----------------------------------------


def test_binary_target_cleveland_style(cfg):
    assert binary_target(cfg) == "num_bin"


def test_binary_target_ulianova_style():
    assert binary_target(ulianova_like_cfg()) == "cardio"


def test_processed_columns_cleveland_style(cfg):
    # 14 raw columns + the new binary target at the end.
    assert processed_columns(cfg) == cfg["columns"] + ["num_bin"]


def test_processed_columns_ulianova_style():
    # id dropped; age is derived but keeps its name (replaced, not added); cardio already there.
    assert processed_columns(ulianova_like_cfg()) == ULIANOVA_COLUMNS[1:]


def test_processed_columns_adds_derived_column_with_new_name():
    cfg = ulianova_like_cfg()
    cfg["derived"] = {"age_years": {"from": "age", "divide_by": 365.25, "floor": True}}
    assert processed_columns(cfg) == ULIANOVA_COLUMNS[1:] + ["age_years"]


# --- validate_data_config --------------------------------------------------------


def test_real_cleveland_config_still_valid(cfg):
    validate_data_config(cfg)


def test_ulianova_like_config_is_valid():
    validate_data_config(ulianova_like_cfg())


@pytest.mark.parametrize("role", ["quasi_identifiers", "sensitive", "numeric", "categorical"])
def test_role_cannot_contain_dropped_identifier(role):
    cfg = ulianova_like_cfg()
    cfg[role] = cfg[role] + ["id"]
    with pytest.raises(ValueError, match=rf"'{role}' contains dropped identifiers.*id"):
        validate_data_config(cfg)


def test_ulianova_feature_without_type_is_detected():
    cfg = ulianova_like_cfg()
    cfg["categorical"].remove("smoke")
    with pytest.raises(ValueError, match="without a type.*smoke"):
        validate_data_config(cfg)


def test_new_derived_column_needs_a_type():
    cfg = ulianova_like_cfg()
    cfg["derived"] = {"age_years": {"from": "age", "divide_by": 365.25, "floor": True}}
    with pytest.raises(ValueError, match="without a type.*age_years"):
        validate_data_config(cfg)
    cfg["numeric"].append("age_years")  # derived columns may have a role
    validate_data_config(cfg)


def test_derived_source_must_exist():
    cfg = ulianova_like_cfg()
    cfg["derived"] = {"age": {"from": "age_days", "divide_by": 365.25}}
    with pytest.raises(ValueError, match="source column 'age_days'"):
        validate_data_config(cfg)


def test_derived_cannot_read_a_dropped_identifier():
    cfg = ulianova_like_cfg()
    cfg["derived"] = {"age": {"from": "id"}}
    with pytest.raises(ValueError, match="source column 'id'"):
        validate_data_config(cfg)


@pytest.mark.parametrize("bounds, message", [
    ([250, 80], "greater than high"),
    ([80], r"\[low, high\]"),
    (["a", 3], r"\[low, high\]"),
])
def test_bad_valid_range_is_rejected(bounds, message):
    cfg = ulianova_like_cfg()
    cfg["valid_ranges"]["ap_hi"] = bounds
    with pytest.raises(ValueError, match=message):
        validate_data_config(cfg)


def test_valid_range_on_unknown_or_dropped_column_is_rejected():
    for col in ("pressure", "id"):
        cfg = ulianova_like_cfg()
        cfg["valid_ranges"][col] = [0, 1]
        with pytest.raises(ValueError, match=f"unknown column '{col}'"):
            validate_data_config(cfg)


@pytest.mark.parametrize("rule, message", [
    (["ap_lo", "=>", "ap_hi"], "unknown operator"),
    (["ap_low", ">", "ap_hi"], "unknown column 'ap_low'"),
    (["ap_lo", ">", "ap_high"], "unknown column 'ap_high'"),
    (["ap_lo", ">"], "must be"),
])
def test_bad_drop_if_rule_is_rejected(rule, message):
    cfg = ulianova_like_cfg()
    cfg["drop_if"] = [rule]
    with pytest.raises(ValueError, match=message):
        validate_data_config(cfg)


def test_drop_if_accepts_a_number_on_the_right():
    cfg = ulianova_like_cfg()
    cfg["drop_if"] = [["ap_hi", "<", 50]]
    validate_data_config(cfg)


@pytest.mark.parametrize("n", [0, -5, 2.5, True, None])
def test_subsample_n_must_be_positive_int(n):
    cfg = ulianova_like_cfg()
    cfg["subsample"]["n"] = n
    with pytest.raises(ValueError, match="subsample n"):
        validate_data_config(cfg)


def test_subsample_stratify_column_must_exist_after_cleaning():
    cfg = ulianova_like_cfg()
    cfg["subsample"]["stratify"] = "id"
    with pytest.raises(ValueError, match="subsample stratify"):
        validate_data_config(cfg)


def test_config_and_cleaning_know_the_same_operators():
    assert DROP_IF_OPERATORS == set(DROP_IF_OPS)
