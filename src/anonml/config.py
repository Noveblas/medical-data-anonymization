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


# Operators allowed in `drop_if` (must match DROP_IF_OPS in anonml/data/preprocessing.py;
# not imported from there to avoid a circular import).
DROP_IF_OPERATORS = {">", ">=", "<", "<=", "==", "!="}


def validate_data_config(cfg: dict) -> None:
    """Check that the dataset config is consistent before using it.

    Column roles are checked against the columns that exist AFTER cleaning
    (raw columns minus drop_identifiers, plus derived columns, plus the binary
    target): see processed_columns. The optional cleaning keys (derived,
    valid_ranges, drop_if, subsample) are checked only if present.
    Raises ValueError with a clear message if something is wrong.
    """
    missing = [key for key in REQUIRED_DATA_KEYS if key not in cfg]
    if missing:
        raise ValueError(f"Missing keys in data config: {missing}")

    raw_columns = set(cfg["columns"])
    dropped = set(cfg.get("drop_identifiers") or [])
    target = cfg["target"]
    target_bin = binary_target(cfg)
    targets = {target, target_bin}
    for role in ("numeric", "categorical"):
        overlap = set(cfg[role]) & targets
        if overlap:
            raise ValueError(f"'{role}' cannot contain target columns: {sorted(overlap)}")

    # Identifiers to drop must exist in the raw file.
    unknown = dropped - raw_columns
    if unknown:
        raise ValueError(f"'drop_identifiers' has columns that are not in 'columns': {sorted(unknown)}")

    # Columns after cleaning. The row rules (ranges, drop_if) run before the
    # binary target is added, so they can only use `before_target`.
    kept = set(processed_columns(cfg))
    before_target = kept - ({target_bin} - raw_columns)

    # Every column named in a role must exist after cleaning (a dropped
    # identifier cannot be a quasi-identifier, a feature, etc.).
    for role in ("quasi_identifiers", "sensitive", "numeric", "categorical"):
        names = set(cfg.get(role) or [])
        if names & dropped:
            raise ValueError(f"'{role}' contains dropped identifiers: {sorted(names & dropped)}")
        unknown = names - kept
        if unknown:
            raise ValueError(f"'{role}' has columns that are not in 'columns': {sorted(unknown)}")
    if target not in kept:
        raise ValueError(f"Target '{target}' is not in 'columns' (or it is dropped)")
    strat_col = cfg.get("stratify")
    if strat_col and strat_col not in kept:
        raise ValueError(f"stratify column '{strat_col}' does not exist after cleaning")

    # Each feature is either numeric or categorical, never both, and none is forgotten.
    numeric, categorical = set(cfg["numeric"]), set(cfg["categorical"])
    both = numeric & categorical
    if both:
        raise ValueError(f"Columns listed as numeric AND categorical: {sorted(both)}")
    features = kept - targets
    untyped = features - numeric - categorical
    if untyped:
        raise ValueError(f"Columns without a type (add them to numeric or categorical): {sorted(untyped)}")

    _validate_cleaning_rules(cfg, raw_columns - dropped, before_target, kept)

    # Missing-value strategies.
    valid = {"mode", "median", "mean", "drop"}
    for col, strategy in (cfg["missing_strategy"] or {}).items():
        if col not in kept:
            raise ValueError(f"missing_strategy refers to unknown column '{col}'")
        if strategy not in valid:
            raise ValueError(f"Unknown missing strategy '{strategy}' for '{col}' (use {sorted(valid)})")
        if strategy in {"median", "mean"} and col not in numeric:
            raise ValueError(f"'{strategy}' only makes sense for numeric columns, not '{col}'")

    # Split: either fractions that add up to 1 (Cleveland: 0.70 / 0.15 / 0.15) or
    # numbers of rows (Ulianova: 4000 / 1500 / 1500), never a mix of both.
    split = cfg["split"]
    sizes = [split["train"], split["val"], split["test"]]
    if all(isinstance(v, int) and not isinstance(v, bool) for v in sizes):
        if any(v <= 0 for v in sizes):
            raise ValueError(f"Split row counts must be positive, got {sizes}")
        n_rows = (cfg.get("subsample") or {}).get("n")
        if n_rows is not None and sum(sizes) != n_rows:
            raise ValueError(f"Split row counts must add up to subsample n = {n_rows}, got {sum(sizes)}")
    elif any(isinstance(v, int) and not isinstance(v, bool) and v > 1 for v in sizes):
        raise ValueError(f"Split must be all fractions or all row counts, got {sizes}")
    else:
        total = sum(sizes)
        if abs(total - 1.0) > 1e-9:
            raise ValueError(f"Split fractions must sum to 1, got {total}")


def _is_number(value) -> bool:
    """True for int/float values (bool is excluded: True is not a number here)."""
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _validate_cleaning_rules(cfg: dict, sources: set, before_target: set, kept: set) -> None:
    """Check the optional cleaning keys: derived, valid_ranges, drop_if, subsample.

    sources: raw columns minus the dropped identifiers (what `derived` can read).
    before_target: columns that exist when valid_ranges and drop_if are applied.
    kept: columns after cleaning (subsample is drawn after cleaning).
    """
    # derived: {new_column: {from: source, divide_by: number, floor: bool}}
    for new_col, rule in (cfg.get("derived") or {}).items():
        if not isinstance(rule, dict) or "from" not in rule:
            raise ValueError(f"derived '{new_col}' needs a 'from' column")
        if rule["from"] not in sources:
            raise ValueError(f"derived '{new_col}': source column '{rule['from']}' is not in 'columns'")
        if "divide_by" in rule and (not _is_number(rule["divide_by"]) or rule["divide_by"] == 0):
            raise ValueError(f"derived '{new_col}': divide_by must be a non-zero number")
        unknown_keys = set(rule) - {"from", "divide_by", "floor"}
        if unknown_keys:
            raise ValueError(f"derived '{new_col}' has unknown keys: {sorted(unknown_keys)}")

    # valid_ranges: {column: [low, high]}
    for col, bounds in (cfg.get("valid_ranges") or {}).items():
        if col not in before_target:
            raise ValueError(f"valid_ranges refers to unknown column '{col}'")
        if not (isinstance(bounds, (list, tuple)) and len(bounds) == 2 and all(map(_is_number, bounds))):
            raise ValueError(f"valid_ranges '{col}' must be [low, high] with two numbers")
        if bounds[0] > bounds[1]:
            raise ValueError(f"valid_ranges '{col}': low {bounds[0]} is greater than high {bounds[1]}")

    # drop_if: list of [left column, operator, right column or number]
    for rule in cfg.get("drop_if") or []:
        if not (isinstance(rule, (list, tuple)) and len(rule) == 3):
            raise ValueError(f"drop_if rule {rule} must be [column, operator, column or number]")
        left, op, right = rule
        if left not in before_target:
            raise ValueError(f"drop_if rule {rule}: unknown column '{left}'")
        if op not in DROP_IF_OPERATORS:
            raise ValueError(f"drop_if rule {rule}: unknown operator '{op}' (use {sorted(DROP_IF_OPERATORS)})")
        if isinstance(right, str):
            if right not in before_target:
                raise ValueError(f"drop_if rule {rule}: unknown column '{right}'")
        elif not _is_number(right):
            raise ValueError(f"drop_if rule {rule}: right side must be a column name or a number")

    # subsample: {n: positive int, seed: int (optional), stratify: column (optional)}
    opts = cfg.get("subsample")
    if opts:
        n = opts.get("n")
        if not (isinstance(n, int) and not isinstance(n, bool) and n > 0):
            raise ValueError(f"subsample n must be a positive integer, got {n!r}")
        seed = opts.get("seed")
        if seed is not None and not (isinstance(seed, int) and not isinstance(seed, bool)):
            raise ValueError(f"subsample seed must be an integer, got {seed!r}")
        strat_col = opts.get("stratify")
        if strat_col and strat_col not in kept:
            raise ValueError(f"subsample stratify column '{strat_col}' does not exist after cleaning")


def binary_target(cfg: dict) -> str:
    """Name of the binary (0/1) target column used by the models and the attacks.

    If the config binarizes the target (Cleveland: num -> num_bin), it is the new column;
    otherwise the target itself is already binary (Ulianova: cardio).
    """
    opts = cfg.get("binarize_target") or {}
    if opts.get("enabled", False):
        return opts["new_name"]
    return cfg["target"]


def processed_columns(cfg: dict) -> list[str]:
    """Columns of the processed splits (data/processed/<name>/*.csv), without row_id.

    Raw columns minus the dropped identifiers, plus derived columns with a new name,
    plus the binary target when it is a new column. Cleveland: the 14 raw columns + num_bin.
    """
    dropped = set(cfg.get("drop_identifiers") or [])
    columns = [col for col in cfg["columns"] if col not in dropped]
    columns += [col for col in (cfg.get("derived") or {}) if col not in columns]
    target_bin = binary_target(cfg)
    if target_bin not in columns:
        columns.append(target_bin)
    return columns


def output_dirs(cfg: dict) -> dict[str, Path]:
    """Absolute output folders for this dataset: <dir>/<name>/ for each output type."""
    name = cfg["name"]
    return {
        key.replace("_dir", ""): resolve_path(folder) / name
        for key, folder in cfg["output"].items()
    }
