"""Phase 2 pipeline: anonymize the train split with every method in the config.

Two kinds of methods:

1. Microaggregation (kmeans, mdav), level "basic": one run for each k in
   min_group_size.

    data/processed/<name>/train.csv
        --method (MICROAGGREGATION_METHODS[name])-->  anonymized train + group of every record
        --info_loss.summarize-->     metrics (IL, observed k, group sizes, ...)
        check: observed k >= k, same rows and row_id order, non-QI columns unchanged
        save:  data/anonymized/<name>/<method>_k<k>.csv
               results/tables/<name>/anonymization/<method>_k<k>_groups.csv
               results/tables/<name>/anonymization_summary.csv  (one row per run)
               one row per run appended to results/experiments.csv

2. Synthetic generators, ONE run each (k does not apply): tabpfn (level "medium") and
   qwen_c, qwen_a, qwen_b (level "high", three variants of Qwen3-1.7B).

    data/processed/<name>/train.csv
        --synthetic.generate_valid_rows(SYNTHETIC_METHODS[name])-->  new records
        --synthetic.add_num_bin / privacy_metrics-->  binary target, exact copies, DCR
        save:  data/anonymized/<name>/<method>.csv  (same columns as the processed train
               without row_id; Cleveland: 14 columns + num_bin, Ulianova: 12 columns)
               results/tables/<name>/synthetic_summary.csv  (one row per method)
               results/tables/<name>/qwen_lora_loss.csv     (qwen_b, when LoRA is trained)
               one row appended to results/experiments.csv

The two summary tables are separate because their columns differ (groups and IL
against generated/discarded rows and DCR). Running a subset of methods (--methods)
only replaces the rows of those methods in the summary tables.
"""
from __future__ import annotations

import csv
import json
import logging
from datetime import date
from functools import partial
from pathlib import Path

import pandas as pd

from anonml.anonymization import synthetic
from anonml.anonymization.base import split_qi
from anonml.anonymization.info_loss import summarize
from anonml.anonymization.kmeans_microagg import kmeans_microaggregation
from anonml.anonymization.mdav import mdav_microaggregation
from anonml.config import load_config, output_dirs, resolve_path, validate_data_config
from anonml.utils.io import ensure_dir, save_table
from anonml.utils.seed import set_seed

# Method name in the config -> function.
# Microaggregation: (df, qi, categorical, k, **params) -> (anonymized df, labels, details).
MICROAGGREGATION_METHODS = {
    "kmeans": kmeans_microaggregation,
    "mdav": mdav_microaggregation,
}
# Synthetic generators: (train, data_cfg, n_samples, seed, **params) -> new rows
# (synthetic.generated_columns, real codes). partial fixes the Qwen variant of each method.
SYNTHETIC_METHODS = {
    "tabpfn": synthetic.tabpfn_generate,
    "qwen_c": partial(synthetic.qwen_generate, variant="c"),
    "qwen_a": partial(synthetic.qwen_generate, variant="a"),
    "qwen_b": partial(synthetic.qwen_generate, variant="b"),
}
IMPLEMENTED_METHODS = set(MICROAGGREGATION_METHODS) | set(SYNTHETIC_METHODS)
# Methods with randomness: only these receive the seed. MDAV is deterministic, so
# its seed column is left empty instead of suggesting the seed changed anything.
SEEDED_METHODS = {"kmeans", "tabpfn", "qwen_c", "qwen_a", "qwen_b"}
# Level of each method (column 'level' of results/experiments.csv).
LEVELS = {"kmeans": "basic", "mdav": "basic", "tabpfn": "medium",
          "qwen_c": "high", "qwen_a": "high", "qwen_b": "high"}
# Variant of each method (column 'variant'); empty for methods without variants.
VARIANTS = {"qwen_c": "c", "qwen_a": "a", "qwen_b": "b"}


def load_train(data_cfg: dict) -> pd.DataFrame:
    """Read the processed train split written by anonml-eda (row_id is a normal column)."""
    path = output_dirs(data_cfg)["processed"] / "train.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run anonml-eda first")
    return pd.read_csv(path)


def run_paths(anon_cfg: dict, data_cfg: dict, run_name: str) -> dict[str, Path]:
    """Where one run (e.g. 'kmeans_k3') is saved: anonymized table and group of every record.

    Used by the pipeline to write the files and by the notebooks to read them back.
    """
    return {
        "anonymized": resolve_path(anon_cfg["output_dir"]) / data_cfg["name"] / f"{run_name}.csv",
        "groups": output_dirs(data_cfg)["tables"] / "anonymization" / f"{run_name}_groups.csv",
    }


def check_output(original: pd.DataFrame, anonymized: pd.DataFrame, qi: list[str],
                 k: int, observed_k: int) -> None:
    """Stop with a clear error if the anonymized table breaks one of our rules."""
    if observed_k < k:
        raise RuntimeError(f"k-anonymity not reached: observed k = {observed_k} < {k}")
    if not original["row_id"].equals(anonymized["row_id"]):
        raise RuntimeError("Rows were reordered, added or lost")
    others = [c for c in original.columns if c not in qi]
    if not original[others].equals(anonymized[others]):
        raise RuntimeError("A column that is not a quasi-identifier was modified")


def log_experiment(path: Path, values: dict) -> None:
    """Append one row to results/experiments.csv, keeping the columns of its header.

    Columns of the header that are not in `values` are left empty (e.g. reid_rate,
    filled later by the attack stage). The id is the next integer.
    """
    with open(path, newline="", encoding="utf-8") as f:
        rows = list(csv.reader(f))
    header = rows[0]
    n_previous = sum(1 for r in rows[1:] if r)
    row = {"id": n_previous + 1, **values}
    text = path.read_text(encoding="utf-8")
    with open(path, "a", newline="", encoding="utf-8") as f:
        if text and not text.endswith("\n"):
            f.write("\n")                        # the header line may have no line break
        csv.DictWriter(f, fieldnames=header, extrasaction="ignore").writerow(row)


def method_params(anon_cfg: dict, method: str) -> dict:
    """Parameters of a method, from its section of the config.

    A method named <family>_<variant> (qwen_c, qwen_a, qwen_b) first takes the keys of
    the <family> section (qwen) and then those of its own section, which override them.
    """
    family = method.split("_")[0]
    params = dict(anon_cfg.get(family) or {}) if family != method else {}
    params.update(anon_cfg.get(method) or {})
    return params


def update_summary(path: Path, new_rows: pd.DataFrame) -> pd.DataFrame:
    """Write a summary table, replacing only the rows of the methods in new_rows.

    So running one method (anonml-anonymize --methods tabpfn) keeps the rows of the
    other methods from earlier runs. Returns the full table.
    """
    if path.exists():
        old = pd.read_csv(path)
        old = old[~old["method"].isin(new_rows["method"])]
        if not old.empty:
            new_rows = pd.concat([old, new_rows], ignore_index=True)
    save_table(new_rows, path)
    return new_rows


def run_anonymization(
    anon_cfg: dict,
    data_cfg: dict | None = None,
    logger: logging.Logger | None = None,
    author: str = "team",
) -> pd.DataFrame:
    """Run every method in anon_cfg['methods']: microaggregation once per k, synthetic once.

    Returns the summary table of the microaggregation runs of this call (empty if only
    synthetic methods were run); the synthetic results are in synthetic_summary.csv.
    """
    log = logger or logging.getLogger("anonml")
    data_cfg = data_cfg or load_config(anon_cfg["data_config"])
    validate_data_config(data_cfg)
    seed = anon_cfg["seed"]
    set_seed(seed)

    unknown = set(anon_cfg["methods"]) - IMPLEMENTED_METHODS
    if unknown:
        raise NotImplementedError(f"Methods not implemented yet: {sorted(unknown)}")

    name = data_cfg["name"]
    qi = data_cfg["quasi_identifiers"]
    categorical = data_cfg["categorical"]
    sensitive = data_cfg["sensitive"][0]
    _, categorical_qi = split_qi(qi, categorical)

    train = load_train(data_cfg)
    out_dir = ensure_dir(resolve_path(anon_cfg["output_dir"]) / name)
    tables_dir = ensure_dir(output_dirs(data_cfg)["tables"])
    experiments_log = resolve_path(anon_cfg["experiments_log"])
    log.info("Train split: %d records. QIs: %s (mode for %s)", len(train), qi, categorical_qi)

    summary, synthetic_summary = [], []
    for method in anon_cfg["methods"]:
        params = method_params(anon_cfg, method)
        run_seed = seed if method in SEEDED_METHODS else None
        if method in SYNTHETIC_METHODS:
            row = run_synthetic(method, params, run_seed, train, anon_cfg, data_cfg,
                                experiments_log, author, log)
            synthetic_summary.append(row)
            continue
        if run_seed is not None:
            params["seed"] = run_seed
        for k in anon_cfg["min_group_size"]:
            anonymized, labels, details = MICROAGGREGATION_METHODS[method](
                train, qi, categorical, k, **params)
            metrics = summarize(train, anonymized, labels, qi, categorical_qi, sensitive)
            check_output(train, anonymized, qi, k, metrics["observed_k"])

            run_name = f"{method}_k{k}"
            paths = run_paths(anon_cfg, data_cfg, run_name)
            save_table(anonymized, paths["anonymized"])
            groups = pd.DataFrame({"row_id": train["row_id"], "group": labels})
            save_table(groups, paths["groups"])

            row = {"method": method, "min_group_size": k, "seed": run_seed, **details, **metrics}
            summary.append(row)
            log.info(
                "%s: %d groups (sizes %d-%d), observed k = %d, IL = %.2f %%, "
                "changed %s, %s homogeneous groups = %.1f %%",
                run_name, metrics["n_groups"], metrics["smallest_group"],
                metrics["largest_group"], metrics["observed_k"], metrics["il_ratio"],
                {c: metrics[f"changed_{c}"] for c in categorical_qi},
                sensitive, metrics[f"{sensitive}_pct_groups_homogeneous"],
            )
            log_experiment(experiments_log, {
                "date": date.today().isoformat(),
                "author": author,
                "level": LEVELS[method],
                "method": method,
                "min_group_size": k,
                "seed": run_seed,
                "info_loss": round(metrics["il_ratio"], 3),
                "notes": (
                    f"IL = 100*SSE/SST on scaled QIs (%); observed_k={metrics['observed_k']}; "
                    f"groups={metrics['n_groups']}; output={run_name}.csv"
                ),
            })

    summary = pd.DataFrame(summary)
    if not summary.empty:
        update_summary(tables_dir / "anonymization_summary.csv", summary)
    if synthetic_summary:
        update_summary(tables_dir / "synthetic_summary.csv", pd.DataFrame(synthetic_summary))
    log.info("Anonymized files in %s; summaries in %s", out_dir, tables_dir)
    return summary


def run_synthetic(
    method: str, params: dict, seed: int, train: pd.DataFrame, anon_cfg: dict,
    data_cfg: dict, experiments_log: Path, author: str, log: logging.Logger,
) -> dict:
    """One run of a synthetic generator: generate, check, save and log. Returns its summary row.

    params come from method_params: n_samples is the number of rows to release; the rest
    (e.g. t, n_permutations) is passed to the generator.

    Besides the privacy metrics: duplicated_rows = released rows equal to another released
    row (counted, not removed); for qwen_a, example_copies = released rows equal to one of
    the example rows shown in its prompt.
    """
    params = dict(params)
    n_samples = params.pop("n_samples")
    batch_size = params.pop("batch_size", None)     # optional (Ulianova): rows per batch
    if batch_size:
        # Big datasets: n_samples rows as batches of batch_size rows, each saved and reusable.
        batch_dir = resolve_path(anon_cfg["output_dir"]) / data_cfg["name"] / "batches"
        rows, stats = synthetic.generate_in_batches(
            SYNTHETIC_METHODS[method], train, data_cfg, n_samples, seed, batch_size,
            batch_dir, method, logger=log, **params)
    else:
        rows, stats = synthetic.generate_valid_rows(
            SYNTHETIC_METHODS[method], train, data_cfg, n_samples, seed, logger=log, **params)
    rows = synthetic.add_num_bin(rows, data_cfg)
    privacy = synthetic.privacy_metrics(rows, train, data_cfg)
    columns = synthetic.generated_columns(data_cfg)
    privacy["duplicated_rows"] = int(rows[columns].duplicated().sum())
    if "n_example_rows" in params:
        examples, _ = synthetic.select_example_rows(train, params["n_example_rows"],
                                                    params["example_seed"])
        privacy["example_copies"] = synthetic.exact_copies(rows, examples, data_cfg)

    path = run_paths(anon_cfg, data_cfg, method)["anonymized"]      # <method>.csv, no k
    save_table(rows, path)

    # dicts (the LoRA settings) as JSON, so the note stays on one line
    settings = "; ".join(f"{key}={json.dumps(value) if isinstance(value, dict) else value}"
                         for key, value in params.items())
    extra = "".join(f"{key}={privacy[key]}; " for key in ("duplicated_rows", "example_copies")
                    if key in privacy)
    extra += "".join(f"{key}={stats[key]}; " for key in ("unparsed_lines", "llm_calls",
                                                         "n_batches", "reused_batches")
                     if key in stats)
    if batch_size:
        extra += f"batch_size={batch_size}; "
    log.info(
        "%s: %d valid rows (%d generated, %d discarded, %d attempts) in %.0f s; "
        "exact copies = %d; DCR mean = %.3f (train-train reference %.3f)",
        method, stats["n_valid"], stats["n_generated"], stats["n_discarded"],
        stats["attempts"], stats["seconds"], privacy["exact_copies"],
        privacy["dcr_mean"], privacy["ref_dcr_mean"],
    )
    log_experiment(experiments_log, {
        "date": date.today().isoformat(),
        "author": author,
        "level": LEVELS[method],
        "method": method,
        "variant": VARIANTS.get(method, ""),
        "seed": seed,
        "dcr": round(privacy["dcr_mean"], 3),
        "exact_copies": privacy["exact_copies"],
        "notes": (
            f"DCR = mean distance to closest train record, {len(columns)} columns scaled with train; "
            f"train-train reference DCR={privacy['ref_dcr_mean']:.3f}; "
            f"rows={stats['n_valid']}; generated={stats['n_generated']}; "
            f"discarded={stats['n_discarded']}; attempts={stats['attempts']}; "
            f"time={stats['seconds']:.0f} s; {extra}{settings}; output={path.name}"
        ),
    })
    batch = {"batch_size": batch_size} if batch_size else {}       # Cleveland: no column
    return {"method": method, "variant": VARIANTS.get(method, ""), "seed": seed,
            **params, **batch, **stats, **privacy}
