"""Record-linkage (re-identification) attack on microaggregated data.

Attacker model ("prosecutor", the worst case):
    - knows the REAL quasi-identifiers (age, sex, trestbps, chol, fbs) of a person,
      e.g. from a check-up record or public information;
    - knows that this person is in the released dataset.

Attack, for every person (target) of the original train split:
    1. Put the QIs on a common scale with the mean and std of the original train
       (the same z-scores used for anonymization; otherwise chol dominates).
    2. Compute the Euclidean distance from the target to every released record.
    3. The candidates are the released records at the minimum distance. After
       microaggregation all members of a group share their QIs, so the candidates
       are a whole group.
    4. The attacker picks one candidate at random. The probability of picking the
       right person is 1 / n_candidates if the right person is among the candidates,
       and 0 otherwise.

Ground truth: row_id is kept in kmeans/mdav files, so we know which released record
really belongs to the target. The attacker does NOT use row_id; only we do, to score.

Metrics (summarize_linkage):
    reid_rate         mean probability of re-identification over all targets
                      (= expected fraction of people re-identified)
    group_found_rate  fraction of targets whose own record is among the candidates
    max_risk          highest probability for a single person (at most 1/k if the
                      own group is found)
On the original (non-anonymized) data with unique QIs the reid_rate is 1.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from anonml.anonymization.base import fit_scaler, scale


def linkage_attack(
    original: pd.DataFrame,
    released: pd.DataFrame,
    qi: list[str],
    id_col: str = "row_id",
    tol: float = 1e-9,
) -> pd.DataFrame:
    """Attack every record of `original` and return one row per target.

    Columns of the result:
        row_id         id of the target
        n_candidates   released records at the minimum distance
        found          True if the target's own record is among the candidates
        p_reid         probability of re-identifying the target (found / n_candidates)
        min_distance   distance (scaled QIs) to the closest released record
    `tol` decides when two distances count as equal (floating-point noise).
    """
    if set(original[id_col]) != set(released[id_col]):
        raise ValueError("original and released must contain the same row_id values")

    # 1. Scaling learned on the original train (as in the anonymization step).
    X_orig = original[qi].to_numpy(dtype=float)
    X_rel = released[qi].to_numpy(dtype=float)
    mean, std = fit_scaler(X_orig)
    Z_orig, Z_rel = scale(X_orig, mean, std), scale(X_rel, mean, std)

    # 2. Distance matrix: D[i, j] = distance from target i to released record j.
    #    212 x 212 is small, so the whole matrix fits in memory.
    D = np.sqrt(((Z_orig[:, None, :] - Z_rel[None, :, :]) ** 2).sum(axis=2))

    # 3. Candidates: released records at the minimum distance of each target.
    min_dist = D.min(axis=1)
    candidates = D <= min_dist[:, None] + tol
    n_candidates = candidates.sum(axis=1)

    # 4. Ground truth (only for scoring): position of each target's own released record.
    position = {rid: j for j, rid in enumerate(released[id_col].to_numpy())}
    own = np.array([position[rid] for rid in original[id_col].to_numpy()])
    found = candidates[np.arange(len(original)), own]

    return pd.DataFrame({
        id_col: original[id_col].to_numpy(),
        "n_candidates": n_candidates,
        "found": found,
        "p_reid": found / n_candidates,
        "min_distance": min_dist,
    })


def summarize_linkage(per_target: pd.DataFrame) -> dict:
    """Summary metrics of linkage_attack's output (see the module docstring)."""
    return {
        "n_targets": len(per_target),
        "reid_rate": float(per_target["p_reid"].mean()),
        "group_found_rate": float(per_target["found"].mean()),
        "max_risk": float(per_target["p_reid"].max()),
        "mean_candidates": float(per_target["n_candidates"].mean()),
    }
