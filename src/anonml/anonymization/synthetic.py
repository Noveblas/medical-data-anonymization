"""Synthetic data from pretrained generators (medium level: TabPFN; later: Qwen3).

Unlike microaggregation, a synthetic generator does not modify the real records:
it learns the joint distribution of the train split and samples NEW records.
There are no groups and no k: k-anonymity does not apply. Privacy is measured
instead by how close the synthetic records are to the real ones (exact copies
and DCR, distance to closest record).

Data flow (shared by every generator):

    train.csv (generated_columns: Cleveland the 14 original columns, Ulianova 12; row_id NOT used)
        --generator (e.g. tabpfn_generate)-->  raw rows with real codes
        --postprocess-->  rounded like train (integers, decimals of e.g. oldpeak, no -0.0)
        --validate-->     invalid rows discarded (NaN, unknown codes, out of range)
        (repeat until n_samples valid rows or MAX_ATTEMPTS)  -> generate_valid_rows
        --add_num_bin-->  binary target recomputed from the target if the EDA adds one
                          (Cleveland: num_bin from num; Ulianova: nothing, cardio is generated)
        --privacy_metrics / utility_metrics-->  how close to train / how similar

Each generator is a function with the signature (train, data_cfg, n_samples, seed,
**params) -> DataFrame with the generated columns in real codes, registered in the
pipeline: `tabpfn_generate` (medium level) and `qwen_generate` (high level, three
variants of Qwen3-1.7B: c = column descriptions only, a = descriptions + 10 real
example rows, b = after LoRA fine-tuning on train).
"""
from __future__ import annotations

import gc
import json
import logging
import math
import os
import re
import time
from pathlib import Path

import numpy as np
import pandas as pd

from anonml.anonymization.base import fit_scaler, scale
from anonml.config import binary_target, output_dirs, processed_columns, resolve_path
from anonml.data.loader import file_sha256
from anonml.data.preprocessing import binarize_target, whole_number_columns
from anonml.utils.io import load_json, save_json, save_table
from anonml.utils.seed import set_seed

# A numeric value is invalid if it is outside the train range widened by 50 % of
# that range on each side: [min - 0.5 * (max - min), max + 0.5 * (max - min)].
# Same criterion as the feasibility test (2026-12-08). It only removes absurd
# values (e.g. age 150); values a bit outside the train range are kept.
RANGE_MARGIN = 0.5

# Generate again, at most this many times in total, if some rows are discarded.
MAX_ATTEMPTS = 3

# Largest number of decimals looked for when detecting how train is rounded.
MAX_DECIMALS = 6


def generated_columns(data_cfg: dict) -> list[str]:
    """Columns a generator writes: the columns of the processed train split as they are
    after cleaning, without row_id and without the binary target when the EDA adds it.

    - Dropped identifiers are not generated (Ulianova: `id`).
    - Derived columns appear as they are after cleaning (Ulianova: age in years).
    - A binary target added by the EDA (Cleveland: num_bin) is not generated; it is
      recomputed from the target with add_num_bin. A target that is already binary
      (Ulianova: cardio) is generated directly.
    E.g. Cleveland: the 14 raw columns (age ... num); Ulianova: the 12 columns without id.
    row_id is never generated (a synthetic record is not a real patient).
    """
    added = binary_target(data_cfg) if (data_cfg.get("binarize_target") or {}).get("enabled") else None
    return [col for col in processed_columns(data_cfg) if col != added]


# --- Common part: post-processing ------------------------------------------------------

def n_decimals(values: pd.Series) -> int:
    """Smallest number of decimals that writes every (non-missing) value exactly.

    E.g. oldpeak 2.3, 1.5, 0.0 -> 1; age 63.0 -> 0.
    """
    values = values.dropna().to_numpy(dtype=float)
    for d in range(MAX_DECIMALS + 1):
        if np.allclose(values, np.round(values, d), rtol=0, atol=1e-9):
            return d
    return MAX_DECIMALS


def postprocess(raw: pd.DataFrame, train: pd.DataFrame, data_cfg: dict) -> pd.DataFrame:
    """Round the generated values the way they are written in train.

    - Columns whose train values are all whole numbers (age, trestbps, chol, ...,
      and the coded columns) are rounded to integers. They are detected from train,
      not written by hand, so the same code works for another dataset.
    - Other columns (oldpeak) are rounded to the number of decimals used in train.
    - -0.0 becomes 0.0 (adding 0.0 does it: in floating point -0.0 + 0.0 = +0.0).
    Codes are NOT checked here (validate does it) and missing values are kept.
    """
    columns = generated_columns(data_cfg)
    # whole_number_columns only looks at float columns; integer columns (num) are whole too.
    integer_columns = set(whole_number_columns(train[columns])) | {
        c for c in columns if pd.api.types.is_integer_dtype(train[c])
    }
    out = raw[columns].astype(float).copy()
    for col in columns:
        decimals = 0 if col in integer_columns else n_decimals(train[col])
        out[col] = out[col].round(decimals) + 0.0
    return out


# --- Common part: validation -----------------------------------------------------------

def validate(
    rows: pd.DataFrame, train: pd.DataFrame, data_cfg: dict
) -> tuple[pd.DataFrame, int]:
    """Keep the valid rows. Returns (valid rows, number of discarded rows).

    A row is invalid if:
      1. it has a missing value (NaN) in any column;
      2. a coded column (allowed_values in the data config) has an unknown code;
      3. a numeric column is outside the train range widened by RANGE_MARGIN.
    Valid rows get the column types of train (e.g. num as integer) and a new index 0..n-1.
    """
    columns = generated_columns(data_cfg)
    rows = rows[columns]
    valid = rows.notna().all(axis=1)
    for col, allowed in (data_cfg.get("allowed_values") or {}).items():
        if col in columns:
            valid &= rows[col].isin(allowed)
    for col in data_cfg["numeric"]:
        low, high = train[col].min(), train[col].max()
        margin = RANGE_MARGIN * (high - low)
        valid &= rows[col].between(low - margin, high + margin)
    kept = rows[valid].astype(train[columns].dtypes.to_dict()).reset_index(drop=True)
    return kept, int((~valid).sum())


def add_num_bin(rows: pd.DataFrame, data_cfg: dict) -> pd.DataFrame:
    """Recompute the binary target with the same rule as the EDA (Cleveland: num_bin from num).

    If the config does not binarize the target (Ulianova: cardio is already 0/1), the
    rows are returned unchanged.
    """
    return binarize_target(rows, data_cfg)


def generate_valid_rows(
    generate, train: pd.DataFrame, data_cfg: dict, n_samples: int, seed: int,
    logger: logging.Logger | None = None, **params,
) -> tuple[pd.DataFrame, dict]:
    """Call a generator until there are n_samples valid rows (at most MAX_ATTEMPTS calls).

    generate(train, data_cfg, n_samples, seed, **params) must return the generated
    columns (generated_columns) with real codes. Each call asks only for the rows still missing, with
    seed + attempt number (attempt 0 uses the seed itself), so a retry does not repeat
    the same rows. If fewer than n_samples rows are valid after MAX_ATTEMPTS calls,
    the valid ones are returned and a warning is logged (stats["n_valid"] shows it).

    A generator may also report counters in raw.attrs (a dict that pandas keeps with
    the DataFrame), e.g. qwen_generate gives unparsed_lines and llm_calls. They are
    added up over the attempts and returned in stats.

    Returns (valid rows, stats). stats: n_generated, n_discarded, n_valid, attempts,
    seconds, plus the counters of raw.attrs.
    """
    log = logger or logging.getLogger("anonml")
    start = time.perf_counter()
    batches, n_generated, n_discarded, attempt = [], 0, 0, 0
    n_valid = 0
    counters = {}
    while n_valid < n_samples and attempt < MAX_ATTEMPTS:
        n_missing = n_samples - n_valid
        raw = generate(train, data_cfg, n_missing, seed + attempt, **params)
        kept, discarded = validate(postprocess(raw, train, data_cfg), train, data_cfg)
        batches.append(kept)
        n_generated += len(raw)
        n_discarded += discarded
        n_valid += len(kept)
        for key, value in raw.attrs.items():
            counters[key] = counters.get(key, 0) + value
        attempt += 1
        log.info("Attempt %d: %d rows generated, %d discarded", attempt, len(raw), discarded)
    if n_valid < n_samples:
        log.warning("Only %d of %d valid rows after %d attempts", n_valid, n_samples, attempt)
    rows = pd.concat(batches, ignore_index=True).head(n_samples)
    stats = {
        "n_generated": n_generated,
        "n_discarded": n_discarded,
        "n_valid": len(rows),
        "attempts": attempt,
        "seconds": round(time.perf_counter() - start, 1),
        **counters,
    }
    return rows, stats


# Batch b uses the seed seed + BATCH_SEED_STEP * b. The step is larger than MAX_ATTEMPTS, so
# the seeds of the attempts of one batch (seed + attempt) never repeat those of another batch.
BATCH_SEED_STEP = 10


def generate_in_batches(
    generate, train: pd.DataFrame, data_cfg: dict, n_samples: int, seed: int,
    batch_size: int, batch_dir: Path, name: str, logger: logging.Logger | None = None,
    **params,
) -> tuple[pd.DataFrame, dict]:
    """Generate n_samples valid rows as several batches of batch_size rows (for big datasets).

    Each batch is one call of generate_valid_rows with its own seed (seed + 10 * b), so
    batch 0 gives exactly the rows of a single run with the same seed and size. Every batch
    is saved to batch_dir as <name>_batch<b>.csv plus a .json with its settings and stats,
    written LAST (an interrupted batch is never reused). A batch whose .json matches the
    current settings (generator parameters, seed, size and SHA-256 of train.csv) is read
    back instead of generated again: a long run can be stopped and continued, or extended
    later with more batches, without repeating any batch.

    Returns (all valid rows, stats). Counters (rows generated, discarded, attempts, seconds,
    raw.attrs counters) are added up over the batches; n_batches and reused_batches are added.
    """
    log = logger or logging.getLogger("anonml")
    batch_dir = Path(batch_dir)
    batch_dir.mkdir(parents=True, exist_ok=True)
    columns = generated_columns(data_cfg)
    train_sha = file_sha256(output_dirs(data_cfg)["processed"] / "train.csv")
    n_batches = math.ceil(n_samples / batch_size)
    batches, totals, reused = [], {}, 0
    for b in range(n_batches):
        size = min(batch_size, n_samples - b * batch_size)
        batch_seed = seed + BATCH_SEED_STEP * b
        rows_path = batch_dir / f"{name}_batch{b}.csv"
        meta_path = batch_dir / f"{name}_batch{b}.json"
        settings = json.loads(json.dumps({"params": params, "seed": batch_seed, "n_rows": size,
                                          "train_sha256": train_sha}))
        saved = load_json(meta_path) if meta_path.exists() else None
        if saved is not None and saved["settings"] == settings and rows_path.exists():
            # Same types as train (the CSV does not keep them).
            rows = pd.read_csv(rows_path)[columns].astype(train[columns].dtypes.to_dict())
            stats = saved["stats"]
            reused += 1
            log.info("%s batch %d/%d: reused %s (%d rows)", name, b + 1, n_batches,
                     rows_path.name, len(rows))
        else:
            log.info("%s batch %d/%d: generating %d rows (seed %d)", name, b + 1, n_batches,
                     size, batch_seed)
            rows, stats = generate_valid_rows(generate, train, data_cfg, size, batch_seed,
                                              logger=log, **params)
            save_table(rows, rows_path)
            save_json({"settings": settings, "stats": stats}, meta_path)   # written last
        batches.append(rows)
        for key, value in stats.items():
            totals[key] = totals.get(key, 0) + value
    rows = pd.concat(batches, ignore_index=True)
    totals["seconds"] = round(totals.get("seconds", 0), 1)
    totals.update({"n_batches": n_batches, "reused_batches": reused})
    return rows, totals


# --- Common part: privacy and utility metrics -------------------------------------------

def nearest_distances(
    A: np.ndarray, B: np.ndarray, exclude_self: bool = False, block_size: int = 128
) -> np.ndarray:
    """Euclidean distance from every row of A to its nearest row of B.

    exclude_self=True is for A = B (same rows, same order): row i is not compared
    with itself, so we get the distance to the nearest OTHER record. Two different
    records with identical values still give distance 0.
    The differences are computed exactly (no ||a||^2 - 2ab + ||b||^2 trick), so an
    identical row gives exactly 0. Rows of A are processed in blocks to limit memory
    (block x len(B) x columns numbers at a time).
    """
    out = np.empty(len(A))
    for start in range(0, len(A), block_size):
        block = A[start:start + block_size]
        d = np.sqrt(((block[:, None, :] - B[None, :, :]) ** 2).sum(axis=2))
        if exclude_self:
            rows = np.arange(len(block))
            d[rows, start + rows] = np.inf
        out[start:start + block_size] = d.min(axis=1)
    return out


def dcr(synthetic: pd.DataFrame, train: pd.DataFrame, data_cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """DCR (distance to closest record) of every synthetic row, and the train reference.

    The generated columns (Cleveland: the 14 original ones) are scaled with the mean and std of TRAIN (z-scores, so
    chol does not dominate because of its units) and compared with the Euclidean
    distance. Returns:
      - synthetic_dcr: distance of each synthetic row to the closest train row;
      - reference_dcr: distance of each train row to the closest OTHER train row.
    The reference shows how close real patients naturally are to each other: synthetic
    rows much closer to train than that are suspicious (possible copies).
    """
    columns = generated_columns(data_cfg)
    X_train = train[columns].to_numpy(dtype=float)
    mean, std = fit_scaler(X_train)
    Z_train = scale(X_train, mean, std)
    Z_synth = scale(synthetic[columns].to_numpy(dtype=float), mean, std)
    synthetic_dcr = nearest_distances(Z_synth, Z_train)
    reference_dcr = nearest_distances(Z_train, Z_train, exclude_self=True)
    return synthetic_dcr, reference_dcr


def exact_copies(synthetic: pd.DataFrame, train: pd.DataFrame, data_cfg: dict) -> int:
    """Number of synthetic rows identical to some train row in the generated columns."""
    columns = generated_columns(data_cfg)
    real_rows = set(train[columns].astype(float).itertuples(index=False, name=None))
    return sum(row in real_rows for row in
               synthetic[columns].astype(float).itertuples(index=False, name=None))


def privacy_metrics(synthetic: pd.DataFrame, train: pd.DataFrame, data_cfg: dict) -> dict:
    """Exact copies and DCR summary (mean, median, min, % of rows with DCR = 0).

    The same summary is given for the train-train reference (prefix ref_).
    """
    synthetic_dcr, reference_dcr = dcr(synthetic, train, data_cfg)
    metrics = {"n_synthetic": len(synthetic),
               "exact_copies": exact_copies(synthetic, train, data_cfg)}
    for prefix, d in (("", synthetic_dcr), ("ref_", reference_dcr)):
        metrics[f"{prefix}dcr_mean"] = float(d.mean())
        metrics[f"{prefix}dcr_median"] = float(np.median(d))
        metrics[f"{prefix}dcr_min"] = float(d.min())
        metrics[f"{prefix}dcr_pct_zero"] = float(100 * np.mean(d == 0))
    return metrics


def utility_metrics(
    synthetic: pd.DataFrame, train: pd.DataFrame, data_cfg: dict
) -> dict[str, pd.DataFrame]:
    """Descriptive comparison of synthetic and train, column by column (no models).

    Returns two tables:
      - "numeric": mean and std of every numeric column in train and synthetic, and
        their differences (synthetic - train);
      - "categorical": % of records with each code, for the categorical columns and
        the target (Cleveland: num; Ulianova: cardio), in train and synthetic, and the
        difference in points.
    Prediction with the synthetic data is measured later (feat/data-utility).
    """
    rows = []
    for col in data_cfg["numeric"]:
        t, s = train[col], synthetic[col]
        rows.append({"column": col, "train_mean": t.mean(), "synthetic_mean": s.mean(),
                     "diff_mean": s.mean() - t.mean(), "train_std": t.std(),
                     "synthetic_std": s.std(), "diff_std": s.std() - t.std()})
    numeric = pd.DataFrame(rows)

    rows = []
    for col in data_cfg["categorical"] + [data_cfg["target"]]:
        train_pct = 100 * train[col].value_counts(normalize=True)
        synth_pct = 100 * synthetic[col].value_counts(normalize=True)
        # Every code seen in train or in the synthetic data (a missing one counts as 0 %).
        for code in sorted(set(train_pct.index) | set(synth_pct.index)):
            t, s = train_pct.get(code, 0.0), synth_pct.get(code, 0.0)
            rows.append({"column": col, "code": code, "train_pct": t,
                         "synthetic_pct": s, "diff_pct": s - t})
    categorical = pd.DataFrame(rows)
    return {"numeric": numeric, "categorical": categorical}


# --- TabPFN ------------------------------------------------------------------------------

def codes_to_indices(df: pd.DataFrame, train: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Replace the codes of each column by their position among the sorted train codes.

    E.g. thal 3/6/7 -> 0/1/2, cp 1..4 -> 0..3. Inverse of indices_to_codes.
    """
    out = df.copy()
    for col in columns:
        codes = sorted(train[col].unique())
        out[col] = df[col].map({code: float(i) for i, code in enumerate(codes)})
    return out


def indices_to_codes(df: pd.DataFrame, train: pd.DataFrame, columns: list[str]) -> pd.DataFrame:
    """Replace category indices 0..k-1 by the real codes: index i -> i-th sorted train code.

    Why: TabPFN samples a categorical column with its classifier, which returns the
    POSITION of the class (0..k-1), not the class itself. Found in the feasibility test
    (2026-12-08): thal came out as 0/1/2 instead of 3/6/7 and cp as 0..3 instead of
    1..4; without this conversion 0 of 20 rows were valid. Rounding to the nearest
    valid code would be wrong (cp index 0 means code 1, but index 3 means code 4,
    and thal index 1 means 6, not 3).
    An index that is not a whole number in 0..k-1 becomes NaN (validate discards it).
    """
    out = df.copy()
    for col in columns:
        codes = sorted(train[col].unique())
        out[col] = df[col].map({float(i): code for i, code in enumerate(codes)})
    return out


def tabpfn_generate(
    train: pd.DataFrame, data_cfg: dict, n_samples: int, seed: int,
    t: float = 1.0, n_permutations: int = 3,
) -> pd.DataFrame:
    """Fit TabPFN's unsupervised model on train and sample n_samples new records.

    Returns the generated columns with real codes, before rounding and validation
    (generate_valid_rows does that). Arguments t and n_permutations are passed to
    TabPFN: t = sampling temperature (lower = less random); n_permutations = number
    of random orders of the conditioning columns whose predictions are averaged.

    How TabPFN generates: it fills an empty table column by column (in the order of
    the data config). Each column is predicted from the columns already generated,
    with a TabPFN classifier (categorical columns) or regressor (numeric columns)
    that uses train as context, and a value is sampled from the predicted distribution.

    Categorical columns: ours (data config) + the target, plus any column TabPFN itself
    detects as categorical (<= 40 distinct values and > 10 rows per value: in Cleveland `ca`).
    All of them are converted to indices 0..k-1 BEFORE fitting, because the classifier
    outputs indices and those generated indices are then used to predict the next
    columns; with the original codes in train (thal 3/6/7) they would be compared
    with indices (0/1/2). They are converted back to codes at the end.

    Reproducibility: the seeds of Python (random orders of the columns), NumPy and
    PyTorch (sampling) are fixed, and the classifier and regressor get random_state.
    Imports are done here so the rest of the package (and the tests) works without
    TabPFN, a GPU or the model download.
    """
    import torch
    from tabpfn_extensions import TabPFNClassifier, TabPFNRegressor, TabPFNUnsupervisedModel
    from tabpfn_extensions.utils import infer_categorical_features

    set_seed(seed)              # Python's random (column orders) and NumPy
    torch.manual_seed(seed)     # PyTorch sampling, on CPU and GPU

    columns = generated_columns(data_cfg)
    declared = data_cfg["categorical"] + [data_cfg["target"]]
    X = train[columns].to_numpy(dtype=float)
    # Same rule TabPFN applies inside fit(): our columns + low-cardinality ones.
    cat_idx = infer_categorical_features(X, [columns.index(c) for c in declared])
    categorical = [columns[i] for i in cat_idx]

    encoded = codes_to_indices(train[columns], train, categorical)
    model = TabPFNUnsupervisedModel(
        tabpfn_clf=TabPFNClassifier(random_state=seed),
        tabpfn_reg=TabPFNRegressor(random_state=seed),
    )
    model.set_categorical_features(cat_idx)
    model.fit(encoded.to_numpy(dtype=float))
    out = model.generate_synthetic_data(n_samples=n_samples, t=t, n_permutations=n_permutations)

    raw = pd.DataFrame(out.detach().cpu().numpy(), columns=columns)
    return indices_to_codes(raw, train, categorical)


# --- Qwen3 (high level) ------------------------------------------------------------------
#
# A language model writes patients as text, one per line: "age is 63, sex is 1, ...".
# Three variants of Qwen3-1.7B (decisions.md, 2026-12-08):
#   c: prompt with the column descriptions only (no real row);
#   a: the same prompt + 10 real train rows as examples (select_example_rows);
#   b: the model fine-tuned with LoRA on train (ensure_lora_adapter), asked with a short
#      prefix and no real row.
# The prompt texts are fixed once and copied in decisions.md. They are NOT tuned to get
# better rows: what each variant produces with them is a result.

# Variants (c) and (a). Same text as the feasibility test (viabilidad.py).
QWEN_PROMPT = (
    "You generate synthetic patient records of the {dataset}.\n"
    "Columns:\n{descriptions}\n\n"
    "Write exactly {n_rows} different patients, one per line, in this exact format:\n"
    "{row_format}\n"
    "Write only the {n_rows} lines, nothing else."
)
# Variant (a) only: appended to QWEN_PROMPT.
QWEN_EXAMPLES = "\n\nExamples of real patients:\n{examples}"
# Variant (b): every training text starts with this prefix, and generation starts from it,
# so the model knows from where to write a patient. No chat template.
LORA_PREFIX = "Patient record: "
# Layers of the attention block that get LoRA matrices (as in the feasibility test).
LORA_TARGET_MODULES = ["q_proj", "k_proj", "v_proj", "o_proj"]
# One "column is value" pair: a word, " is ", and a number (sign and decimals optional).
PAIR_PATTERN = re.compile(r"(\w+) is (-?\d+(?:\.\d+)?)")

# Model and tokenizer loaded once and reused by every call of the same run (see load_qwen).
_QWEN_CACHE: dict = {}


def format_value(value) -> str:
    """63.0 -> '63', 2.3 -> '2.3' (whole numbers without '.0', like the codes in the README)."""
    value = float(value)
    return str(int(value)) if value == int(value) else f"{value:g}"


def row_to_text(row, columns: list[str]) -> str:
    """One patient as text, columns in the given order: 'age is 63, sex is 1, ...'."""
    return ", ".join(f"{col} is {format_value(row[col])}" for col in columns)


def parse_rows(text: str, columns: list[str]) -> tuple[list[dict], int]:
    """Read the patients written by the model. Returns (rows, number of unreadable lines).

    Every non-empty line is read with PAIR_PATTERN. A line is a row if it has all the
    columns (Cleveland: 14; in any order; extra words are ignored); otherwise it is
    counted as unreadable.
    """
    rows, unreadable = [], 0
    for line in text.splitlines():
        if not line.strip():
            continue
        found = dict(PAIR_PATTERN.findall(line))
        if all(col in found for col in columns):
            rows.append({col: float(found[col]) for col in columns})
        else:
            unreadable += 1
    return rows, unreadable


def select_example_rows(train: pd.DataFrame, n: int, seed: int) -> tuple[pd.DataFrame, list[int]]:
    """The real train rows shown to variant (a), and their row_id.

    Deterministic (train.sample with a fixed seed), so the attack can compute the same
    rows again; they are not saved to a file. The prompt only uses the generated columns,
    never row_id.
    """
    rows = train.sample(n, random_state=seed)
    return rows, rows["row_id"].tolist()


def column_descriptions(data_cfg: dict) -> str:
    """'- age: age in years' for every column, from the llm section of the data config."""
    descriptions = data_cfg["llm"]["column_descriptions"]
    return "\n".join(f"- {col}: {descriptions[col]}" for col in generated_columns(data_cfg))


def build_prompt(variant: str, data_cfg: dict, n_rows: int,
                 examples: pd.DataFrame | None = None) -> str:
    """Text given to the model. c: descriptions; a: descriptions + examples; b: LORA_PREFIX."""
    if variant == "b":
        return LORA_PREFIX
    columns = generated_columns(data_cfg)
    prompt = QWEN_PROMPT.format(
        dataset=data_cfg["llm"]["dataset_name"],
        descriptions=column_descriptions(data_cfg),
        n_rows=n_rows,
        row_format=", ".join(f"{col} is <value>" for col in columns),
    )
    if variant == "a":
        lines = "\n".join(row_to_text(row, columns) for _, row in examples.iterrows())
        prompt += QWEN_EXAMPLES.format(examples=lines)
    elif variant != "c":
        raise ValueError(f"Unknown Qwen variant '{variant}' (use c, a or b)")
    return prompt


def load_qwen(model_name: str, adapter_dir: Path | None = None, allow_cpu: bool = False):
    """Tokenizer, model (with the LoRA adapter if given) and device, loaded only once.

    generate_valid_rows calls the generator several times; the model stays in
    _QWEN_CACHE so it is not loaded again. Only one model is kept: loading another one
    (e.g. base model, then the fine-tuned one) frees the GPU first.
    """
    key = (model_name, str(adapter_dir))
    if key not in _QWEN_CACHE:
        free_qwen()
        tok, model, device = _load_base_model(model_name, allow_cpu)
        if adapter_dir is not None:
            from peft import PeftModel

            model = PeftModel.from_pretrained(model, str(adapter_dir))
        model.eval()                                   # no dropout when generating
        _QWEN_CACHE[key] = (tok, model, device)
    return _QWEN_CACHE[key]


def free_qwen() -> None:
    """Remove the cached model and give its GPU memory back."""
    _QWEN_CACHE.clear()
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except ImportError:
        pass


def _load_base_model(model_name: str, allow_cpu: bool):
    """Load the pretrained model in bfloat16 on the GPU (downloaded to the Hugging Face cache)."""
    # transformers 5.x on Windows: model.train() tries to download "hub kernels" that need
    # triton, which does not exist on Windows. Must be set before importing transformers.
    os.environ.setdefault("USE_HUB_KERNELS", "NO")
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    if torch.cuda.is_available():
        device, dtype = "cuda", torch.bfloat16
    elif allow_cpu:
        device, dtype = "cpu", torch.float32
    else:
        raise RuntimeError("Qwen needs a CUDA GPU (on the CPU it would take hours). "
                           "Set allow_cpu: true in the qwen section of the config to force it.")
    tok = AutoTokenizer.from_pretrained(model_name)
    model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype).to(device)
    return tok, model, device


def qwen_complete(tok, model, device: str, prompt: str, chat: bool, n_sequences: int,
                  seed: int, temperature: float, top_p: float, top_k: int,
                  max_new_tokens: int, enable_thinking: bool = False) -> list[str]:
    """Sample n_sequences continuations of the prompt and return them as text.

    The seeds of PyTorch (sampling) and NumPy are set to `seed` first, so the same call
    with the same seed gives the same text (on the same GPU and library versions).

    chat=True (variants c, a): the prompt is a user message in Qwen's chat template, with
    thinking mode off so the model writes rows instead of reasoning.
    chat=False (variant b): the prompt is plain text, as in LoRA training.
    """
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)
    if chat:
        prompt = tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                         add_generation_prompt=True,
                                         enable_thinking=enable_thinking)
    inputs = tok(prompt, return_tensors="pt").to(device)
    with torch.no_grad():
        out = model.generate(**inputs, do_sample=True, temperature=temperature, top_p=top_p,
                             top_k=top_k, max_new_tokens=max_new_tokens,
                             num_return_sequences=n_sequences, pad_token_id=tok.pad_token_id)
    n_prompt = inputs["input_ids"].shape[1]               # keep only the new tokens
    return [tok.decode(seq[n_prompt:], skip_special_tokens=True) for seq in out]


def qwen_generate(
    train: pd.DataFrame, data_cfg: dict, n_samples: int, seed: int, variant: str,
    model: str, rows_per_call: int, temperature: float, top_p: float, top_k: int,
    max_new_tokens: int, enable_thinking: bool = False, allow_cpu: bool = False,
    n_example_rows: int | None = None, example_seed: int | None = None,
    adapter_dir: str | None = None, lora: dict | None = None,
) -> pd.DataFrame:
    """Ask Qwen3 for patients until n_samples rows can be read (variant c, a or b).

    Each call asks for rows_per_call rows: variants c and a write them as rows_per_call
    lines of one answer; variant b samples rows_per_call independent answers of one row.
    At most 3 times the calls needed (math.ceil(n_samples / rows_per_call)) are made.
    Call i uses the seed seed * 1000 + i (seed is different in every attempt of
    generate_valid_rows, so no call repeats another one).

    Returns the generated columns with real codes, without rounding or validation (done by
    generate_valid_rows). raw.attrs has unparsed_lines and llm_calls. Rows read beyond
    n_samples in the last call are not used.
    """
    columns = generated_columns(data_cfg)
    examples = None
    if variant == "a":
        examples, _ = select_example_rows(train, n_example_rows, example_seed)
    adapter = None
    if variant == "b":
        adapter = ensure_lora_adapter(train, data_cfg, model, lora, resolve_path(adapter_dir),
                                      allow_cpu)
    prompt = build_prompt(variant, data_cfg, rows_per_call, examples)
    tok, llm, device = load_qwen(model, adapter, allow_cpu)

    max_calls = 3 * math.ceil(n_samples / rows_per_call)
    rows, unparsed, calls = [], 0, 0
    while len(rows) < n_samples and calls < max_calls:
        n_sequences = rows_per_call if variant == "b" else 1
        texts = qwen_complete(tok, llm, device, prompt, chat=variant != "b",
                              n_sequences=n_sequences, seed=seed * 1000 + calls,
                              temperature=temperature, top_p=top_p,
                              top_k=top_k, max_new_tokens=max_new_tokens,
                              enable_thinking=enable_thinking)
        for text in texts:
            parsed, bad = parse_rows(text, columns)
            rows += parsed
            unparsed += bad
        calls += 1
    raw = pd.DataFrame(rows[:n_samples], columns=columns)
    raw.attrs = {"unparsed_lines": unparsed, "llm_calls": calls}
    return raw


# --- Qwen3 variant (b): LoRA fine-tuning -------------------------------------------------

def lora_text(row, columns: list[str]) -> str:
    """One training text: LORA_PREFIX + the patient with the columns in the given order."""
    return LORA_PREFIX + row_to_text(row, columns)


def adapter_metadata(model_name: str, lora: dict, train_path: Path) -> dict:
    """What the adapter depends on. If any of it changes, the adapter is trained again."""
    return {
        "model": model_name,
        "lora": lora,
        "target_modules": LORA_TARGET_MODULES,
        "prefix": LORA_PREFIX,
        "train_sha256": file_sha256(train_path),
    }


def ensure_lora_adapter(train: pd.DataFrame, data_cfg: dict, model_name: str, lora: dict,
                        adapter_dir: Path, allow_cpu: bool = False,
                        logger: logging.Logger | None = None) -> Path:
    """Return the folder of a LoRA adapter trained on train, training it only if needed.

    The adapter is reused when adapter_dir/metadata.json equals adapter_metadata (same
    model, LoRA settings, prefix and train.csv). Otherwise it is trained (train_lora),
    the loss table is saved to results/tables/<name>/qwen_lora_loss.csv, and the metadata
    is written LAST, so an interrupted training is never reused.
    """
    log = logger or logging.getLogger("anonml")
    dirs = output_dirs(data_cfg)
    expected = adapter_metadata(model_name, lora, dirs["processed"] / "train.csv")
    expected = json.loads(json.dumps(expected))          # same types as when read back
    meta_path = adapter_dir / "metadata.json"
    if meta_path.exists():
        saved = load_json(meta_path)
        if saved == expected:
            log.info("LoRA adapter in %s matches the config: reused, not trained", adapter_dir)
            return adapter_dir
        changed = sorted(k for k in expected if saved.get(k) != expected[k])
        log.info("LoRA adapter in %s was trained with other %s: training again",
                 adapter_dir, changed)
    else:
        log.info("No LoRA adapter in %s: training it", adapter_dir)
    val = pd.read_csv(dirs["processed"] / "val.csv")
    losses = train_lora(train, val, data_cfg, model_name, lora, adapter_dir, allow_cpu, log)
    save_table(losses, dirs["tables"] / "qwen_lora_loss.csv")
    save_json(expected, meta_path)
    return adapter_dir


def _batch_loss(tok, model, device: str, texts: list[str], max_length: int):
    """Mean cross-entropy of the model on a batch of texts (padding tokens not counted)."""
    batch = tok([t + tok.eos_token for t in texts], return_tensors="pt", padding=True,
                truncation=True, max_length=max_length).to(device)
    labels = batch["input_ids"].clone()
    labels[batch["attention_mask"] == 0] = -100           # -100 = ignored by the loss
    return model(**batch, labels=labels).loss


def _mean_loss(tok, model, device: str, texts: list[str], batch_size: int,
               max_length: int) -> float:
    """Loss on a set of texts without training (mean of the batch losses)."""
    import torch

    with torch.no_grad():
        losses = [float(_batch_loss(tok, model, device, texts[i:i + batch_size], max_length))
                  for i in range(0, len(texts), batch_size)]
    return float(np.mean(losses))


def train_lora(train: pd.DataFrame, val: pd.DataFrame, data_cfg: dict, model_name: str,
               lora: dict, adapter_dir: Path, allow_cpu: bool = False,
               logger: logging.Logger | None = None) -> pd.DataFrame:
    """Fine-tune Qwen3 with LoRA on the train rows for a fixed number of epochs; save the adapter.

    LoRA keeps the 1.7B weights frozen and trains two small matrices (rank r) added to the
    attention layers. Each epoch: patients in a new random order, each with its columns in
    a new random order (the model learns the rows, not one column order), batches of
    lora["batch_size"], AdamW. No early stopping.

    Losses per epoch (returned as a table):
      train_loss: mean of the training steps (random column orders, what is optimised);
      train_loss_fixed_order, val_loss: train and val evaluated at the end of the epoch,
      with the columns in the order of the data config, so the two are comparable.
    """
    log = logger or logging.getLogger("anonml")
    free_qwen()                                          # the training model needs the GPU
    tok, model, device = _load_base_model(model_name, allow_cpu)
    import torch
    from peft import LoraConfig, get_peft_model

    seed = lora["seed"]
    set_seed(seed)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model.config.use_cache = False                       # cache only helps when generating
    model = get_peft_model(model, LoraConfig(
        r=lora["r"], lora_alpha=lora["alpha"], lora_dropout=lora["dropout"],
        target_modules=LORA_TARGET_MODULES, task_type="CAUSAL_LM"))
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                                  lr=lora["lr"])

    columns = generated_columns(data_cfg)
    size, length = lora["batch_size"], lora["max_length"]
    train_fixed = [lora_text(row, columns) for _, row in train.iterrows()]
    val_fixed = [lora_text(row, columns) for _, row in val.iterrows()]
    history = []
    for epoch in range(1, lora["epochs"] + 1):
        start = time.perf_counter()
        order = rng.permutation(len(train))
        texts = [lora_text(train.iloc[i], list(rng.permutation(columns))) for i in order]
        model.train()
        step_losses = []
        for i in range(0, len(texts), size):
            loss = _batch_loss(tok, model, device, texts[i:i + size], length)
            loss.backward()
            optimizer.step()
            optimizer.zero_grad()
            step_losses.append(loss.item())
        model.eval()
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(step_losses)),
            "train_loss_fixed_order": _mean_loss(tok, model, device, train_fixed, size, length),
            "val_loss": _mean_loss(tok, model, device, val_fixed, size, length),
            "seconds": round(time.perf_counter() - start, 1),
        }
        history.append(row)
        log.info("LoRA epoch %d: train %.3f (fixed order %.3f), val %.3f, %.0f s", epoch,
                 row["train_loss"], row["train_loss_fixed_order"], row["val_loss"],
                 row["seconds"])
    model.save_pretrained(str(adapter_dir))              # only the small LoRA matrices
    del model, optimizer
    free_qwen()
    return pd.DataFrame(history)
