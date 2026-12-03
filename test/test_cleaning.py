"""Tests for cleaning, target binarization and imputation."""
from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from anonml.data import apply_imputer, binarize_target, clean, fit_imputer, whole_number_columns


def test_binarize_target_keeps_original(cfg):
    df = pd.DataFrame({"num": [0, 1, 2, 3, 4, 0]})
    out = binarize_target(df, cfg)
    assert out["num_bin"].tolist() == [0, 1, 1, 1, 1, 0]
    assert out["num"].tolist() == [0, 1, 2, 3, 4, 0]  # original column untouched


def test_clean_drops_duplicates_and_identifiers(cfg):
    cfg["drop_identifiers"] = ["patient_id"]
    df = pd.DataFrame({"patient_id": [7, 7, 8], "num": [0, 0, 3]})
    out = clean(df, cfg)
    assert "patient_id" not in out.columns
    assert len(out) == 2  # the two identical rows became one


def test_clean_does_not_fill_missing_values(raw_df, cfg):
    out = clean(raw_df, cfg)
    assert out[["ca", "thal"]].isna().sum().tolist() == [4, 2]


def test_mode_tie_takes_smallest_value(cfg):
    cfg["missing_strategy"] = {"ca": "mode"}
    train = pd.DataFrame({"ca": [2.0, 2.0, 0.0, 0.0, np.nan]})
    assert fit_imputer(train, cfg) == {"ca": 0.0}


def test_median_strategy(tiny_cfg):
    train = pd.DataFrame({"trestbps": [100.0, 120.0, 200.0, np.nan]})
    assert fit_imputer(train, tiny_cfg) == {"trestbps": 120.0}


def test_apply_imputer_fills_everything_and_casts_ints(raw_df, cfg):
    data = clean(raw_df, cfg)
    fill = fit_imputer(data, cfg)
    out = apply_imputer(data, fill, cfg, whole_number_columns(data))
    assert out.isna().sum().sum() == 0
    assert pd.api.types.is_integer_dtype(out["ca"])
    assert pd.api.types.is_float_dtype(out["oldpeak"])  # has decimals, stays float


def test_column_without_strategy_raises(cfg):
    cfg["missing_strategy"] = {}
    df = pd.DataFrame({"ca": [1.0, np.nan]})
    with pytest.raises(ValueError, match="without a strategy"):
        apply_imputer(df, {}, cfg)


def test_drop_strategy_removes_incomplete_rows(cfg):
    cfg["missing_strategy"] = {"ca": "drop"}
    df = pd.DataFrame({"ca": [1.0, np.nan, 0.0]})
    out = apply_imputer(df, fit_imputer(df, cfg), cfg)
    assert len(out) == 2
