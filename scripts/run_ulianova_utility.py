"""Run the utility stage (downstream prediction) for one dataset from the terminal.

The CLI commands anonml-utility / anonml-predict are not implemented yet, so this
script calls the same Python functions as notebooks/02_baselines.ipynb:

    run_original    models trained on the original train split (reference)
    run_comparison  the same models trained on every release (original, kmeans_k*,
                    mdav_k*, ...) and evaluated on the ORIGINAL test split

and appends one row per release and model (test ROC-AUC) to results/experiments.csv.

Usage (from the repository root, defaults are the Ulianova configs):

    python scripts/run_ulianova_utility.py
    python scripts/run_ulianova_utility.py --data configs/ulianova/data.yaml \
        --prediction configs/ulianova/prediction.yaml --author claude-code
"""
from __future__ import annotations

import argparse
import datetime
import time

import matplotlib

matplotlib.use("Agg")  # draw figures without opening windows

from anonml.anonymization.pipeline import LEVELS, VARIANTS, log_experiment  # noqa: E402
from anonml.config import load_config, resolve_path  # noqa: E402
from anonml.prediction.train import run_original  # noqa: E402
from anonml.utility.downstream import run_comparison  # noqa: E402


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description="Train the models on every release and evaluate them.")
    parser.add_argument("--data", default="configs/ulianova/data.yaml", help="data config")
    parser.add_argument("--prediction", default="configs/ulianova/prediction.yaml", help="prediction config")
    parser.add_argument("--author", default="team", help="'author' column of results/experiments.csv")
    parser.add_argument("--no-log", action="store_true", help="do not write to results/experiments.csv")
    args = parser.parse_args(argv)

    data_cfg = load_config(args.data)
    settings = load_config(args.prediction)

    start = time.perf_counter()
    run_original(data_cfg, settings)
    print(f"run_original: {time.perf_counter() - start:.1f} s")

    start = time.perf_counter()
    _, test, figure = run_comparison(data_cfg, settings)
    print(f"run_comparison: {time.perf_counter() - start:.1f} s (figure: {figure})")

    columns = ["scenario", "model", "roc_auc", "delta_roc_auc", "accuracy", "f1"]
    print(test[columns].round(3).to_string(index=False))

    if args.no_log:
        return
    # One row per (release, model): metric_original = ROC-AUC of the same model trained
    # on the original train, metric_anonymized = ROC-AUC trained on the release.
    log_path = resolve_path("results/experiments.csv")
    today = datetime.date.today().isoformat()
    for row in test.itertuples():
        family, k = row.family, row.k
        method = row.scenario.split("_k")[0] if family in ("kmeans", "mdav") else row.scenario
        level = LEVELS.get(method, "reference")      # same levels as anonml-anonymize
        log_experiment(log_path, {
            "date": today,
            "author": args.author,
            "level": level,
            "method": method,
            "variant": VARIANTS.get(method, ""),
            "min_group_size": "" if k is None or k != k else int(k),   # k != k is True for NaN
            "seed": data_cfg["seed"],
            "metric_original": f"{row.roc_auc - row.delta_roc_auc:.6f}",
            "metric_anonymized": "" if row.scenario == "original" else f"{row.roc_auc:.6f}",
            "notes": f"utility (run_comparison); {row.model}; {data_cfg['name']}; "
                     f"test ROC-AUC; n={row.n_test}",
        })
    print(f"{len(test)} rows appended to {log_path}")


if __name__ == "__main__":
    main()
