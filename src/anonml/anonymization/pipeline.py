"""Phase 2 pipeline: anonymize the train split for every method and every k.

Data flow (for each k in min_group_size):

    data/processed/<name>/train.csv
        --method (METHODS[name])-->  anonymized train + group of every record
        --info_loss.summarize-->     metrics (IL, observed k, group sizes, ...)
        check: observed k >= k, same rows and row_id order, non-QI columns unchanged
        save:  data/anonymized/<name>/<method>_k<k>.csv
               results/tables/<name>/anonymization/<method>_k<k>_groups.csv
               results/tables/<name>/anonymization_summary.csv  (one row per run)
               one row per run appended to results/experiments.csv

Methods implemented so far: kmeans, mdav.
"""
from __future__ import annotations

import csv
import logging
from datetime import date
from pathlib import Path

import pandas as pd

from anonml.anonymization.base import split_qi
from anonml.anonymization.info_loss import summarize
from anonml.anonymization.kmeans_microagg import kmeans_microaggregation
from anonml.anonymization.mdav import mdav_microaggregation
from anonml.config import load_config, output_dirs, resolve_path, validate_data_config
from anonml.utils.io import ensure_dir, save_table
from anonml.utils.seed import set_seed

# Method name in the config -> function. Every function has the signature
# (df, qi, categorical, k, **params) -> (anonymized df, labels, details).
METHODS = {
    "kmeans": kmeans_microaggregation,
    "mdav": mdav_microaggregation,
}
IMPLEMENTED_METHODS = set(METHODS)
# Methods with randomness: only these receive the seed. MDAV is deterministic, so
# its seed column is left empty instead of suggesting the seed changed anything.
SEEDED_METHODS = {"kmeans"}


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


def run_anonymization(
    anon_cfg: dict,
    data_cfg: dict | None = None,
    logger: logging.Logger | None = None,
    author: str = "team",
) -> pd.DataFrame:
    """Run every method in anon_cfg['methods'] for every k. Returns the summary table."""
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
    log.info("Train split: %d records. QIs: %s (mode for %s)", len(train), qi, categorical_qi)

    summary = []
    for method in anon_cfg["methods"]:
        params = dict(anon_cfg.get(method) or {})
        run_seed = seed if method in SEEDED_METHODS else None
        if run_seed is not None:
            params["seed"] = run_seed
        for k in anon_cfg["min_group_size"]:
            anonymized, labels, details = METHODS[method](train, qi, categorical, k, **params)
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
            log_experiment(resolve_path(anon_cfg["experiments_log"]), {
                "date": date.today().isoformat(),
                "author": author,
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
    save_table(summary, tables_dir / "anonymization_summary.csv")
    log.info("Anonymized files in %s; summary in %s", out_dir, tables_dir)
    return summary
