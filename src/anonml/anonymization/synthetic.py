"""Synthetic data from pretrained generators (medium level: TabPFN; later: Qwen3).

Unlike microaggregation, a synthetic generator does not modify the real records:
it learns the joint distribution of the train split and samples NEW records.
There are no groups and no k: k-anonymity does not apply. Privacy is measured
instead by how close the synthetic records are to the real ones (exact copies
and DCR, distance to closest record).

Data flow (shared by every generator):

    train.csv (14 original columns, row_id NOT used)
        --generator (e.g. tabpfn_generate)-->  raw rows with real codes
        --postprocess-->  rounded like train (integers, decimals of oldpeak, no -0.0)
        --validate-->     invalid rows discarded (NaN, unknown codes, out of range)
        (repeat until n_samples valid rows or MAX_ATTEMPTS)  -> generate_valid_rows
        --add_num_bin-->  num_bin recomputed from num (same rule as the EDA)
        --privacy_metrics / utility_metrics-->  how close to train / how similar

Only `tabpfn_generate` is specific to TabPFN. A new generator (Qwen) only needs a
function with the same signature, (train, data_cfg, n_samples, seed, **params) ->
DataFrame with the 14 original columns in real codes, registered in the pipeline.
"""
from __future__ import annotations

import logging
import time

import numpy as np
import pandas as pd

from anonml.anonymization.base import fit_scaler, scale
from anonml.data.preprocessing import binarize_target, whole_number_columns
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
    """The 14 original columns (age ... num). row_id is not generated (not a real patient)."""
    return list(data_cfg["columns"])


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
    """Recompute the binary target (num_bin) from num, with the same rule as the EDA."""
    return binarize_target(rows, data_cfg)


def generate_valid_rows(
    generate, train: pd.DataFrame, data_cfg: dict, n_samples: int, seed: int,
    logger: logging.Logger | None = None, **params,
) -> tuple[pd.DataFrame, dict]:
    """Call a generator until there are n_samples valid rows (at most MAX_ATTEMPTS calls).

    generate(train, data_cfg, n_samples, seed, **params) must return the 14 original
    columns with real codes. Each call asks only for the rows still missing, with
    seed + attempt number (attempt 0 uses the seed itself), so a retry does not repeat
    the same rows. If fewer than n_samples rows are valid after MAX_ATTEMPTS calls,
    the valid ones are returned and a warning is logged (stats["n_valid"] shows it).

    Returns (valid rows, stats). stats: n_generated, n_discarded, n_valid, attempts, seconds.
    """
    log = logger or logging.getLogger("anonml")
    start = time.perf_counter()
    batches, n_generated, n_discarded, attempt = [], 0, 0, 0
    n_valid = 0
    while n_valid < n_samples and attempt < MAX_ATTEMPTS:
        n_missing = n_samples - n_valid
        raw = generate(train, data_cfg, n_missing, seed + attempt, **params)
        kept, discarded = validate(postprocess(raw, train, data_cfg), train, data_cfg)
        batches.append(kept)
        n_generated += len(raw)
        n_discarded += discarded
        n_valid += len(kept)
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
    }
    return rows, stats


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

    The 14 original columns are scaled with the mean and std of TRAIN (z-scores, so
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
    """Number of synthetic rows identical to some train row in the 14 original columns."""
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
        the target (num), in train and synthetic, and the difference in points.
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

    Returns the 14 original columns with real codes, before rounding and validation
    (generate_valid_rows does that). Arguments t and n_permutations are passed to
    TabPFN: t = sampling temperature (lower = less random); n_permutations = number
    of random orders of the conditioning columns whose predictions are averaged.

    How TabPFN generates: it fills an empty table column by column (in the order of
    the data config). Each column is predicted from the columns already generated,
    with a TabPFN classifier (categorical columns) or regressor (numeric columns)
    that uses train as context, and a value is sampled from the predicted distribution.

    Categorical columns: ours (data config) + the target, plus any column TabPFN itself
    detects as categorical (<= 40 distinct values and > 10 rows per value: here `ca`).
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
