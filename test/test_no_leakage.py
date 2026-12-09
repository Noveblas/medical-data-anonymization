"""No information from validation/test may be used before the split.

Checks: the splits are disjoint and complete, stratified, reproducible, and the
imputation values are learned from the training split only.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from anonml.data import clean, fit_imputer, split_data
from anonml.eda.pipeline import prepare_data
from anonml.utils.io import load_json


def _splits(raw_df, cfg):
    return split_data(clean(raw_df, cfg), cfg)


def test_splits_are_disjoint_and_complete(raw_df, cfg):
    train, val, test = _splits(raw_df, cfg)
    ids = [set(part.index) for part in (train, val, test)]
    assert not (ids[0] & ids[1]) and not (ids[0] & ids[2]) and not (ids[1] & ids[2])
    assert ids[0] | ids[1] | ids[2] == set(raw_df.index)


def test_split_sizes_follow_config(raw_df, cfg):
    train, val, test = _splits(raw_df, cfg)
    n = len(raw_df)
    assert abs(len(train) / n - cfg["split"]["train"]) < 0.02
    assert abs(len(val) / n - cfg["split"]["val"]) < 0.02
    assert abs(len(test) / n - cfg["split"]["test"]) < 0.02


def test_splits_are_stratified(raw_df, cfg):
    data = clean(raw_df, cfg)
    overall = data["num_bin"].mean()
    for part in split_data(data, cfg):
        assert abs(part["num_bin"].mean() - overall) < 0.03


def test_split_is_reproducible(raw_df, cfg):
    first = [part.index.tolist() for part in _splits(raw_df, cfg)]
    second = [part.index.tolist() for part in _splits(raw_df, cfg)]
    assert first == second
    cfg["seed"] = cfg["seed"] + 1
    other = [part.index.tolist() for part in _splits(raw_df, cfg)]
    assert other != first


def test_imputer_ignores_values_outside_train(cfg):
    """Train mode is 0 but the full data mode is 3: the imputer must give 0."""
    cfg["missing_strategy"] = {"ca": "mode"}
    train = pd.DataFrame({"ca": [0.0, 0.0, 1.0, np.nan]})
    test = pd.DataFrame({"ca": [3.0, 3.0, 3.0, 3.0, 3.0]})
    full = pd.concat([train, test])
    assert full["ca"].mode().iloc[0] == 3.0
    assert fit_imputer(train, cfg) == {"ca": 0.0}


def test_pipeline_learns_fill_values_from_train_only(raw_df, tmp_outputs):
    """End to end: saved fill values = modes of the train split, and val/test
    only change in the cells that were missing."""
    cfg = tmp_outputs
    result = prepare_data(cfg)
    train_raw, val_raw, test_raw = _splits(raw_df, cfg)

    saved = load_json(_processed_dir(cfg) / "imputation.json")
    assert saved["fitted_on"] == "train"
    for col in cfg["missing_strategy"]:
        assert saved["fill_values"][col] == train_raw[col].mode().sort_values().iloc[0]

    for name, before in (("train", train_raw), ("val", val_raw), ("test", test_raw)):
        after = result[name]
        assert after.index.tolist() == before.index.tolist()
        known = before.notna()
        assert (after[known] == before[known]).sum().sum() == known.sum().sum()
        for col, allowed in cfg["allowed_values"].items():
            assert after[col].isin(allowed).all()

    # The processed files keep the original row number to trace records.
    saved_train = pd.read_csv(_processed_dir(cfg) / "train.csv")
    assert saved_train["row_id"].tolist() == train_raw.index.tolist()


def test_pipeline_calls_imputer_with_train_rows_only(raw_df, tmp_outputs, monkeypatch):
    """Spy on fit_imputer: the pipeline must pass it exactly the train rows.

    Needed because in Cleveland the train modes equal the full-data modes, so
    comparing values alone would not detect a leak.
    """
    from anonml.eda import pipeline

    seen = []
    real_fit = pipeline.fit_imputer

    def spy(df, cfg):
        seen.append(set(df.index))
        return real_fit(df, cfg)

    monkeypatch.setattr(pipeline, "fit_imputer", spy)
    pipeline.prepare_data(tmp_outputs)
    train, _, _ = _splits(raw_df, tmp_outputs)
    assert seen == [set(train.index)]


def _processed_dir(cfg):
    from anonml.config import output_dirs

    return output_dirs(cfg)["processed"]
