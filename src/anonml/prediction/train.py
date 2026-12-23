"""Verify EDA exports and run the original-data baseline without scoring test."""

import matplotlib.pyplot as plt
import pandas as pd

from anonml.config import binary_target, output_dirs, validate_data_config
from anonml.data import (
    apply_imputer,
    clean,
    fit_imputer,
    load_raw,
    split_data,
    subsample,
    validate_raw,
)
from anonml.prediction.evaluate import (
    evaluate_split,
    grouped_importance,
    interpret_validation,
    train_spearman,
    validation_figures,
)
from anonml.prediction.models import build_models, features
from anonml.utils.io import load_json, save_figure, save_table


def load_splits(cfg):
    """Verify exported rows and imputation against the current raw data and EDA rules."""
    validate_data_config(cfg)
    raw = load_raw(cfg)
    validate_raw(raw, cfg)
    # Same steps as the EDA: clean -> optional subsample (Ulianova) -> split.
    parts = split_data(subsample(clean(raw, cfg), cfg), cfg)
    fills = fit_imputer(parts[0], cfg)
    directory = output_dirs(cfg)["processed"]
    metadata = load_json(directory / "imputation.json")
    if metadata["fitted_on"] != "train" or metadata["fill_values"] != fills:
        raise ValueError("Stale imputation metadata; regenerate the EDA exports")
    splits = {}
    seen = set()
    for name, part in zip(("train", "val", "test"), parts, strict=True):
        frame = pd.read_csv(directory / f"{name}.csv", index_col="row_id")
        if not frame.index.is_unique or seen.intersection(frame.index):
            raise ValueError(f"Duplicated or overlapping row_id in {name}")
        seen.update(frame.index)
        expected = apply_imputer(part, fills, cfg).rename_axis("row_id")
        if not frame.sort_index().astype(float).equals(expected.sort_index().astype(float)):
            raise ValueError(f"Stale {name} rows or values; regenerate the EDA exports")
        splits[name] = frame
    return splits


def fit_models(train, cfg, settings):
    """Fit fresh pipelines on this training frame only (original or a future replacement)."""
    models = build_models(cfg, settings)
    predictors = features(train, cfg)
    labels = train[binary_target(cfg)]  # num_bin for Cleveland, cardio for Ulianova
    for model in models.values():
        model.fit(predictors, labels)
    return models


def run_original(cfg, settings):
    """Return fitted models, aggregate tables and saved plot paths. Never score test."""
    parts = load_splits(cfg)
    models = fit_models(parts["train"], cfg, settings)
    metrics = pd.concat(
        [evaluate_split(models, parts[name], cfg, name) for name in ("train", "val")],
        ignore_index=True,
    )
    importance, coefficients = interpret_validation(models, parts["val"], cfg, settings)
    spearman, pairs = train_spearman(parts["train"], cfg)
    groups = list(pairs[["feature_1", "feature_2"]].itertuples(index=False, name=None))
    tables = {
        "metrics": metrics,
        "importance": importance,
        "coefficients": coefficients,
        "train_spearman": spearman,
        "correlated_pairs": pairs,
        "grouped_importance": grouped_importance(models, parts["val"], cfg, settings, groups),
    }
    dirs = output_dirs(cfg)
    for name, table in tables.items():
        save_table(
            table, dirs["tables"] / "prediction" / f"{name}.csv", index=name == "train_spearman"
        )
    paths = {}
    for name, fig in validation_figures(models, parts["val"], cfg, importance).items():
        paths[name] = save_figure(fig, dirs["figures"] / "prediction" / f"{name}.png")
        plt.close(fig)
    return models, tables, paths


def evaluate_final_test(models, cfg):
    """Score frozen pipelines on the verified original test rows without refitting."""
    result = evaluate_split(models, load_splits(cfg)["test"], cfg, "test")
    save_table(result, output_dirs(cfg)["tables"] / "prediction" / "test_metrics.csv")
    return result
