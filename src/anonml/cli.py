"""Command-line entry points, one per pipeline stage.

Each function is registered as a terminal command in pyproject.toml
([project.scripts]). They only parse arguments for now; the real logic
will call the modules in src/anonml/.
"""
from __future__ import annotations

import argparse
from pathlib import Path


def _parse(description: str, default_config: str, argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(default_config),
        help="YAML file with the parameters of this stage",
    )
    return parser.parse_args(argv)


def run_eda(argv=None) -> None:
    """Exploratory data analysis."""
    args = _parse("Run the exploratory data analysis.", "configs/data.yaml", argv)
    raise NotImplementedError("TODO: EDA")


def run_anonymization(argv=None) -> None:
    """Clustering-based anonymization."""
    args = _parse("Anonymize the dataset.", "configs/anonymization.yaml", argv)
    raise NotImplementedError("TODO: anonymization")


def run_attack(argv=None) -> None:
    """Privacy attack on the anonymized data."""
    args = _parse("Attack the anonymized dataset.", "configs/attack.yaml", argv)
    raise NotImplementedError("TODO: attack")


def run_utility(argv=None) -> None:
    """Information loss and distortion metrics."""
    args = _parse("Measure the utility of the anonymized data.", "configs/utility.yaml", argv)
    raise NotImplementedError("TODO: utility")


def run_prediction(argv=None) -> None:
    """Downstream prediction task."""
    args = _parse("Train and evaluate the prediction models.", "configs/prediction.yaml", argv)
    raise NotImplementedError("TODO: prediction")


def run_all(argv=None) -> None:
    """Run every stage in order, each with its default config."""
    for stage in (run_eda, run_anonymization, run_attack, run_utility, run_prediction):
        stage([])