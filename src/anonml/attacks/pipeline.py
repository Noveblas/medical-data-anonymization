"""Phase 3 pipeline: attack every released dataset and log the results.

    data/processed/<name>/train.csv, test.csv      (original records)
    data/anonymized/<name>/<released>.csv          (anonymized / synthetic)
        microaggregated (has row_id):  linkage attack, homogeneous groups,
                                       attribute inference
        synthetic (no row_id):         exact copies, DCR train vs test,
                                       membership inference, attribute inference
        original (reference):          the train split released as it is, attacked
                                       like a microaggregated file (no groups)
    save:  results/tables/<name>/attacks/attack_summary.csv      (one row per release)
           results/tables/<name>/attacks/linkage_<released>.csv  (one row per target)
           results/tables/<name>/attacks/membership_<released>.csv (one row per repetition)
           one row per release appended to results/experiments.csv
           (not if experiments_log is null, as in notebooks/04_attacks.ipynb)

The per-target and per-repetition tables are for the error analysis (who is
re-identified, how stable the AUC is). A release whose file is missing is skipped
with a warning (e.g. qwen_b.csv, which needs a GPU to generate). If the list has no
synthetic release (e.g. Ulianova: only kmeans/mdav), no membership table is written
and the summary has no membership columns.

Dataset-specific names come from the data config: the QIs (quasi_identifiers, typed by
numeric / categorical) and the binary target (binary_target: Cleveland num_bin,
Ulianova cardio).
"""
from __future__ import annotations

import logging
from datetime import date

import pandas as pd

from anonml.anonymization import synthetic
from anonml.anonymization.pipeline import LEVELS, VARIANTS, log_experiment
from anonml.attacks.attribute_inference import attribute_inference_attack, homogeneous_groups
from anonml.attacks.linkage import linkage_attack, summarize_linkage
from anonml.attacks.membership import summarize_synthetic, synthetic_attacks
from anonml.attacks.risk_metrics import check_groups, qi_types, reconstruct_groups
from anonml.config import (
    binary_target,
    load_config,
    output_dirs,
    resolve_path,
    validate_data_config,
)
from anonml.utils.io import ensure_dir, save_table


def load_split(data_cfg: dict, split: str) -> pd.DataFrame:
    """Read a processed split (train / test) written by anonml-eda."""
    path = output_dirs(data_cfg)["processed"] / f"{split}.csv"
    if not path.exists():
        raise FileNotFoundError(f"{path} not found: run anonml-eda first")
    return pd.read_csv(path)


def parse_release(name: str) -> tuple[str, int | None]:
    """'kmeans_k5' -> ('kmeans', 5); 'tabpfn' -> ('tabpfn', None)."""
    if "_k" in name:
        method, k = name.rsplit("_k", 1)
        return method, int(k)
    return name, None


def attack_microaggregated(
    name: str, released: pd.DataFrame, train: pd.DataFrame, test: pd.DataFrame,
    data_cfg: dict, n_neighbors: int, k: int | None, tables_dir,
) -> dict:
    """Linkage + homogeneous groups + attribute inference on a release with row_id."""
    qi = data_cfg["quasi_identifiers"]
    target = binary_target(data_cfg)            # Cleveland: num_bin, Ulianova: cardio
    numeric_qi, categorical_qi = qi_types(data_cfg)

    per_target = linkage_attack(train, released, qi)
    save_table(per_target, tables_dir / f"linkage_{name}.csv")
    row = summarize_linkage(per_target)

    if k is not None:                      # the original data has no groups
        # Group on the numeric QIs and then the categorical ones: two real groups with the same
        # means but a different mode (e.g. Ulianova gender) stay apart; two groups with exactly
        # the same released QIs are one equivalence class for the attacker and are counted once.
        # When the categorical QIs are constant per numeric group (Cleveland), the labels are
        # the same as grouping on the numeric QIs only.
        labels = reconstruct_groups(released, numeric_qi + categorical_qi)
        check_groups(released, labels, categorical_qi, k=k)
        row["n_groups"] = int(labels.max() + 1)
        row.update(homogeneous_groups(released, labels, target))

    row.update(attribute_inference_attack(released, train, test, qi, target, n_neighbors))
    return row


def attack_synthetic(
    name: str, released: pd.DataFrame, train: pd.DataFrame, test: pd.DataFrame,
    data_cfg: dict, n_neighbors: int, repetitions: int, seed: int, tables_dir,
) -> dict:
    """Copies, DCR, membership inference and attribute inference on a synthetic release."""
    qi = data_cfg["quasi_identifiers"]
    target = binary_target(data_cfg)            # Cleveland: num_bin, Ulianova: cardio

    per_rep = synthetic_attacks(released, train, test, data_cfg, repetitions, seed)
    save_table(per_rep, tables_dir / f"membership_{name}.csv")
    row = summarize_synthetic(per_rep, released, train, test, data_cfg)
    # Same DCR as the anonymization stage (closest record of the WHOLE train).
    synthetic_dcr, _ = synthetic.dcr(released, train, data_cfg)
    row["dcr_full_train"] = float(synthetic_dcr.mean())

    row.update(attribute_inference_attack(released, train, test, qi, target, n_neighbors))
    return row


def notes(row: dict) -> str:
    """One-line summary of the attack metrics for the notes column of experiments.csv."""
    keys = ["group_found_rate", "max_risk", "pct_people_homogeneous", "people_copied",
            "closer_to_train", "mia_auc", "mia_auc_std", "acc_members", "acc_non_members",
            "gap", "gap_se"]
    parts = [f"{key}={row[key]:.3f}" if isinstance(row[key], float) else f"{key}={row[key]}"
             for key in keys if key in row]
    return "attack (anonml-attack); " + "; ".join(parts)


def run_attacks(
    attack_cfg: dict,
    data_cfg: dict | None = None,
    logger: logging.Logger | None = None,
    author: str = "team",
) -> pd.DataFrame:
    """Attack every release in attack_cfg['released'] (and the original, if asked)."""
    log = logger or logging.getLogger("anonml")
    data_cfg = data_cfg or load_config(attack_cfg["data_config"])
    validate_data_config(data_cfg)
    seed, n_neighbors = attack_cfg["seed"], attack_cfg["n_neighbors"]

    train, test = load_split(data_cfg, "train"), load_split(data_cfg, "test")
    released_dir = resolve_path(attack_cfg["released_dir"]) / data_cfg["name"]
    tables_dir = ensure_dir(output_dirs(data_cfg)["tables"] / "attacks")
    # experiments_log: null (e.g. from the notebook) = do not append rows to experiments.csv.
    log_path = attack_cfg.get("experiments_log")
    experiments_log = resolve_path(log_path) if log_path else None

    names = (["original"] if attack_cfg.get("include_original") else []) + attack_cfg["released"]
    summary = []
    for name in names:
        method, k = parse_release(name)
        if name == "original":
            released = train
        else:
            path = released_dir / f"{name}.csv"
            if not path.exists():
                log.warning("%s not found: %s skipped", path, name)
                continue
            released = pd.read_csv(path)

        if "row_id" in released.columns:
            row = attack_microaggregated(name, released, train, test, data_cfg,
                                         n_neighbors, k, tables_dir)
            log.info("%s: reid_rate = %.3f, group found = %.3f, attribute gap = %.3f",
                     name, row["reid_rate"], row["group_found_rate"], row["gap"])
        else:
            row = attack_synthetic(name, released, train, test, data_cfg, n_neighbors,
                                   attack_cfg["repetitions"], seed, tables_dir)
            log.info("%s: copies = %d (%d people), MIA AUC = %.3f, attribute gap = %.3f",
                     name, row["exact_copies_train"], row["people_copied"],
                     row["mia_auc"], row["gap"])
        summary.append({"released": name, **row})

        if experiments_log is None:
            continue
        log_experiment(experiments_log, {
            "date": date.today().isoformat(),
            "author": author,
            "level": LEVELS.get(method, "reference"),
            "method": method,
            "variant": VARIANTS.get(method, ""),
            "min_group_size": k,
            "seed": seed,
            "reid_rate": round(row["reid_rate"], 3) if "reid_rate" in row else None,
            "dcr": round(row["dcr_full_train"], 3) if "dcr_full_train" in row else None,
            "exact_copies": row.get("exact_copies_train"),
            "notes": notes(row),
        })

    summary = pd.DataFrame(summary)
    save_table(summary, tables_dir / "attack_summary.csv")
    log.info("Attack tables in %s", tables_dir)
    return summary
