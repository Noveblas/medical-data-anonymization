"""Command-line entry points, one per pipeline stage.

Each function is registered as a terminal command in pyproject.toml
([project.scripts]). They only parse arguments and call the modules in
src/anonml/, where the real logic lives. Implemented so far: anonml-eda,
anonml-anonymize, anonml-attack.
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
    """Phase 1: load, validate, clean and split the data, then run the EDA."""
    args = _parse("Run the exploratory data analysis.", "configs/data.yaml", argv)

    # Draw figures without opening windows (works the same on Mac, Windows and servers).
    import matplotlib

    matplotlib.use("Agg")

    from anonml.config import load_config
    from anonml.eda.pipeline import run_eda as eda_pipeline
    from anonml.utils.logging import get_logger

    logger = get_logger()
    cfg = load_config(args.config)
    logger.info("Config: %s (dataset '%s')", args.config, cfg["name"])
    eda_pipeline(cfg, logger)
    logger.info("EDA finished.")


def run_anonymization(argv=None) -> None:
    """Phase 2: anonymize the train split (every method in the config, for every k)."""
    parser = argparse.ArgumentParser(description="Anonymize the train split.")
    parser.add_argument("--config", type=Path, default=Path("configs/anonymization.yaml"),
                        help="YAML file with the parameters of this stage")
    parser.add_argument("--author", default="team",
                        help="name written in the 'author' column of results/experiments.csv")
    parser.add_argument("--methods", nargs="+", default=None,
                        help="run only these methods (e.g. --methods tabpfn) instead of "
                             "the 'methods' list of the config")
    args = parser.parse_args(argv)

    from anonml.anonymization.pipeline import run_anonymization as anonymization_pipeline
    from anonml.config import load_config
    from anonml.utils.logging import get_logger

    logger = get_logger()
    cfg = load_config(args.config)
    if args.methods:
        cfg["methods"] = args.methods      # only for this run; the YAML is not changed
    logger.info("Config: %s (methods %s, k = %s)", args.config, cfg["methods"], cfg["min_group_size"])
    anonymization_pipeline(cfg, logger=logger, author=args.author)
    logger.info("Anonymization finished.")


def run_attack(argv=None) -> None:
    """Phase 3: attack every anonymized / synthetic dataset (and the original as reference)."""
    parser = argparse.ArgumentParser(description="Attack the anonymized datasets.")
    parser.add_argument("--config", type=Path, default=Path("configs/attack.yaml"),
                        help="YAML file with the parameters of this stage")
    parser.add_argument("--author", default="team",
                        help="name written in the 'author' column of results/experiments.csv")
    args = parser.parse_args(argv)

    from anonml.attacks.pipeline import run_attacks
    from anonml.config import load_config
    from anonml.utils.logging import get_logger

    logger = get_logger()
    cfg = load_config(args.config)
    logger.info("Config: %s (released %s)", args.config, cfg["released"])
    run_attacks(cfg, logger=logger, author=args.author)
    logger.info("Attacks finished.")


def run_utility(argv=None) -> None:
    """Information loss and distortion metrics."""
    _parse("Measure the utility of the anonymized data.", "configs/utility.yaml", argv)
    raise NotImplementedError("TODO: utility")


def run_prediction(argv=None) -> None:
    """Downstream prediction task."""
    _parse("Train and evaluate the prediction models.", "configs/prediction.yaml", argv)
    raise NotImplementedError("TODO: prediction")


def run_all(argv=None) -> None:
    """Run every stage in order, each with its default config."""
    for stage in (run_eda, run_anonymization, run_attack, run_utility, run_prediction):
        stage([])