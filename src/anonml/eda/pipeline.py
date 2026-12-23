"""Phase 1 pipeline: load -> validate -> clean -> (subsample) -> split -> impute -> describe.

Data flow:

    raw file --load_raw--> raw --validate_raw--> (report)
        raw --clean_with_report--> data (full, still with missing values)
                                   + cleaning_steps.csv (rows removed by each rule)
        data --subsample--> data (only if the config has `subsample`)
        data --split_data--> train / val / test
        train --fit_imputer--> fill values  (learned from train ONLY)
        each split --apply_imputer--> data/processed/<name>/{train,val,test}.csv
        data --global profiling / pre-anonymization privacy--> tables and figures
        train (before imputation) --diagnosis-related comparisons--> tables and figures
"""
from __future__ import annotations

import logging

import matplotlib.pyplot as plt
import pandas as pd

from anonml.config import binary_target, output_dirs, validate_data_config
from anonml.data import (
    apply_imputer,
    clean_with_report,
    fit_imputer,
    load_raw,
    split_data,
    split_summary,
    subsample,
    validate_raw,
)
from anonml.eda import plots, privacy, profiling
from anonml.utils.io import ensure_dir, save_figure, save_json, save_table
from anonml.utils.seed import set_seed


def prepare_data(cfg: dict, logger: logging.Logger | None = None) -> dict:
    """Load, validate, clean, split and impute. Saves the processed splits.

    Returns a dict with the cleaned full data ('data', after the optional
    subsample), the imputed splits ('train', 'val', 'test'), the original
    training split ('train_before_imputation'), the validation report, the
    fill values and the table of cleaning steps ('cleaning_steps').
    """
    log = logger or logging.getLogger("anonml")
    validate_data_config(cfg)
    set_seed(cfg["seed"])
    dirs = output_dirs(cfg)
    processed_dir = ensure_dir(dirs["processed"])

    raw = load_raw(cfg)
    report = validate_raw(raw, cfg)
    log.info("Loaded %s: %d rows x %d columns, SHA-256 OK", cfg["raw_file"], *raw.shape)
    log.info("Missing values: %s (%d rows)", report["missing_per_column"], report["rows_with_missing"])

    data, steps = clean_with_report(raw, cfg)
    for step in steps[1:]:  # steps[0] is the raw row count
        log.info("Cleaning (%s) %s: %d rows removed, %d left",
                 step["step"], step["rule"], step["rows_removed"], step["rows_after"])

    # Optional subsample (big datasets), drawn BEFORE the split. Everything after
    # this point (split, EDA tables, privacy tables) uses only these rows.
    if cfg.get("subsample"):
        opts = cfg["subsample"]
        before = len(data)
        data = subsample(data, cfg)
        if len(data) == before:
            log.info("Subsample: n=%d >= %d clean rows, all rows kept", opts["n"], before)
        else:
            log.info("Subsample: %d of %d clean rows (seed %s, stratified by %s)",
                     len(data), before, opts.get("seed", cfg["seed"]), opts.get("stratify"))
        steps.append({"step": "subsample", "rule": f"random sample of n={opts['n']}",
                      "rows_removed": before - len(data), "rows_after": len(data)})
    cleaning_steps = pd.DataFrame(steps)
    if "tables" in dirs:
        save_table(cleaning_steps, ensure_dir(dirs["tables"]) / "cleaning_steps.csv")

    train, val, test = split_data(data, cfg)
    log.info("Split (stratified by %s): train=%d, val=%d, test=%d",
             cfg.get("stratify"), len(train), len(val), len(test))

    fill_values = fit_imputer(train, cfg)  # <- train only
    log.info("Imputation values learned on train: %s", fill_values)
    # Keep numeric dtypes as read instead of inferring integer casts from the splits.
    splits = {
        name: apply_imputer(part, fill_values, cfg)
        for name, part in {"train": train, "val": val, "test": test}.items()
    }

    for name, part in splits.items():
        # row_id is for traceability, not a feature for future models.
        save_table(part.rename_axis("row_id"), processed_dir / f"{name}.csv", index=True)
    save_json(
        {"fitted_on": "train", "fill_values": fill_values, "int_columns": []},
        processed_dir / "imputation.json",
    )
    log.info("Processed splits saved in %s", processed_dir)
    return {
        "data": data,
        **splits,
        "train_before_imputation": train,
        "report": report,
        "fill_values": fill_values,
        "cleaning_steps": cleaning_steps,
    }


def run_eda(cfg: dict, logger: logging.Logger | None = None) -> dict:
    """Run the full phase 1: prepare the data and write every EDA table and figure.

    Returns a summary dict (also handy to display in the notebook).
    """
    log = logger or logging.getLogger("anonml")
    prepared = prepare_data(cfg, log)
    data = prepared["data"]
    train = prepared["train_before_imputation"]
    dirs = output_dirs(cfg)
    tables_dir, figures_dir = ensure_dir(dirs["tables"]), ensure_dir(dirs["figures"])

    target = cfg["target"]
    target_bin = binary_target(cfg)  # Cleveland: num_bin; Ulianova: cardio (= target)
    # Do not repeat the column when the target is already binary.
    target_columns = [target] if target_bin == target else [target, target_bin]
    threshold = (cfg.get("binarize_target") or {}).get("threshold", 0)
    eda_cfg = cfg.get("eda") or {}
    factor = eda_cfg.get("iqr_factor", 1.5)
    k_values = eda_cfg.get("k_values", [3, 5, 10])
    dpi = eda_cfg.get("figure_dpi", 150)
    qi = cfg["quasi_identifiers"]

    # --- Tables ---------------------------------------------------------------
    splits = {name: prepared[name] for name in ("train", "val", "test")}
    corr = profiling.correlation_matrix(train, cfg)
    by_qi = privacy.privacy_by_qi_prefix(data, qi, k_values)
    class_dist = privacy.class_size_distribution(data, qi)
    tables = {
        "column_profile": profiling.column_profile(data, cfg),
        "categorical_counts": profiling.value_counts_table(data, cfg["categorical"]),
        "target_distribution": profiling.value_counts_table(data, target_columns),
        "outliers_iqr": profiling.outliers_iqr(data, cfg["numeric"], factor),
        "outlier_records": profiling.outlier_records(data, cfg["numeric"], factor),
        "correlations_spearman": corr,
        "target_rate_by_category": profiling.target_rate_by_category(
            train, cfg["categorical"], target_bin
        ),
        "split_summary": split_summary(splits, cfg.get("stratify")),
        "privacy_by_qi": by_qi,
        "class_size_distribution": class_dist,
    }
    for name, table in tables.items():
        save_table(table, tables_dir / f"{name}.csv", index=(name == "correlations_spearman"))
    save_json(prepared["report"], tables_dir / "validation_report.json")
    # Already saved by prepare_data; added here so the summary lists every table.
    tables["cleaning_steps"] = prepared["cleaning_steps"]
    log.info("%d tables saved in %s", len(tables), tables_dir)

    # --- Figures --------------------------------------------------------------
    figures = {
        "target_distribution": plots.plot_target(data, target, target_bin, threshold),
        "numeric_distributions": plots.plot_numeric_distributions(train, cfg["numeric"], target_bin),
        "numeric_boxplots": plots.plot_numeric_boxplots(train, cfg["numeric"], target_bin),
        "categorical_counts": plots.plot_categorical_counts(train, cfg["categorical"], target_bin),
        "correlations": plots.plot_correlations(corr),
        "privacy_by_qi": plots.plot_privacy_by_qi(by_qi, k_values),
        "class_sizes": plots.plot_class_sizes(class_dist, qi),
    }
    figure_paths = {}
    for name, fig in figures.items():
        figure_paths[name] = save_figure(fig, figures_dir / f"{name}.png", dpi=dpi)
        plt.close(fig)
    log.info("%d figures saved in %s", len(figures), figures_dir)

    risk = privacy.privacy_summary(data, qi, k_values)
    log.info("Privacy with QI %s: %d classes, min k = %d, %.1f%% unique records",
             qi, risk["n_classes"], risk["min_k"], risk["pct_unique"])
    return {
        "report": prepared["report"],
        "fill_values": prepared["fill_values"],
        "privacy": risk,
        "tables": tables,
        "figures": figure_paths,
        "dirs": {**dirs},
    }
