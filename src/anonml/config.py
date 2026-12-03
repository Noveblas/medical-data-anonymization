"""Load and check the YAML configuration files.

All paths in the configs are relative to the repository root, so the code works
the same from the terminal, from VS Code and from a notebook in notebooks/.
"""
from __future__ import annotations

from pathlib import Path

import yaml

# src/anonml/config.py -> parents[2] is the repository root.
# This works because the package is installed in editable mode (pip install -e .).
PROJECT_ROOT = Path(__file__).resolve().parents[2]

# Keys that configs/data.yaml must always contain.
REQUIRED_DATA_KEYS = [
    "name", "raw_file", "columns", "target", "quasi_identifiers", "sensitive",
    "numeric", "categorical", "missing_strategy", "split", "seed", "output",
]


def resolve_path(path: str | Path) -> Path:
    """Return an absolute path. Relative paths are taken from the repository root."""
    path = Path(path)
    return path if path.is_absolute() else PROJECT_ROOT / path


def load_config(path: str | Path) -> dict:
    """Read a YAML file and return it as a dictionary.

    The path may be relative to the current folder or to the repository root.
    """
    path = Path(path)
    if not path.exists():
        path = resolve_path(path)
    text = path.read_text(encoding="utf-8")
    _check_no_placeholders(text, path)
    return yaml.safe_load(text)


def _check_no_placeholders(text: str, path: Path) -> None:
    """Fail early (with a clear message) if the YAML still has '<<FILL ...>>' placeholders.

    Checked on the raw text because an unquoted placeholder is not even valid YAML.
    """
    lines = [
        f"  line {number}: {line.strip()}"
        for number, line in enumerate(text.splitlines(), start=1)
        if "<<FILL" in line.split("#")[0]  # ignore comments
    ]
    if lines:
        raise ValueError(f"{path} still has placeholders to fill:\n" + "\n".join(lines))


def validate_data_config(cfg: dict) -> None:
    """Check that the dataset config is consistent before using it.

    Raises ValueError with a clear message if something is wrong.
    """
    missing = [key for key in REQUIRED_DATA_KEYS if key not in cfg]
    if missing:
        raise ValueError(f"Missing keys in data config: {missing}")

    columns = set(cfg["columns"])
    target = cfg["target"]
    target_bin = (cfg.get("binarize_target") or {}).get("new_name")
    targets = {target, target_bin} - {None}
    for role in ("numeric", "categorical"):
        overlap = set(cfg[role]) & targets
        if overlap:
            raise ValueError(f"'{role}' cannot contain target columns: {sorted(overlap)}")

    # Every column named in a role must exist in the file.
    for role in ("quasi_identifiers", "sensitive", "numeric", "categorical", "drop_identifiers"):
        unknown = set(cfg.get(role) or []) - columns
        if unknown:
            raise ValueError(f"'{role}' has columns that are not in 'columns': {sorted(unknown)}")
    if target not in columns:
        raise ValueError(f"Target '{target}' is not in 'columns'")

    # Each feature is either numeric or categorical, never both, and none is forgotten.
    numeric, categorical = set(cfg["numeric"]), set(cfg["categorical"])
    both = numeric & categorical
    if both:
        raise ValueError(f"Columns listed as numeric AND categorical: {sorted(both)}")
    features = columns - {target} - set(cfg.get("drop_identifiers") or [])
    untyped = features - numeric - categorical
    if untyped:
        raise ValueError(f"Columns without a type (add them to numeric or categorical): {sorted(untyped)}")

    # Missing-value strategies.
    valid = {"mode", "median", "mean", "drop"}
    for col, strategy in (cfg["missing_strategy"] or {}).items():
        if col not in columns:
            raise ValueError(f"missing_strategy refers to unknown column '{col}'")
        if strategy not in valid:
            raise ValueError(f"Unknown missing strategy '{strategy}' for '{col}' (use {sorted(valid)})")
        if strategy in {"median", "mean"} and col not in numeric:
            raise ValueError(f"'{strategy}' only makes sense for numeric columns, not '{col}'")

    # Split fractions must add up to 1.
    split = cfg["split"]
    total = split["train"] + split["val"] + split["test"]
    if abs(total - 1.0) > 1e-9:
        raise ValueError(f"Split fractions must sum to 1, got {total}")


def output_dirs(cfg: dict) -> dict[str, Path]:
    """Absolute output folders for this dataset: <dir>/<name>/ for each output type."""
    name = cfg["name"]
    return {
        key.replace("_dir", ""): resolve_path(folder) / name
        for key, folder in cfg["output"].items()
    }
