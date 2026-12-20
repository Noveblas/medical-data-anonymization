"""Privacy attacks on synthetic data: DCR train vs test and membership inference.

Synthetic files (tabpfn, qwen_*) have no row_id: no synthetic row "is" a patient, so
record linkage does not apply. The question is whether the generator memorized the
train split. The real test split is the control: it was never used to fit the
generators, so a synthetic dataset should be no closer to train than to test.

All distances use the generated columns (attack_columns: the original columns of the
data config that are in the processed splits, e.g. the 14 Cleveland columns), scaled
with the mean and std of train (the same scaling as synthetic.dcr), and the Euclidean
distance.

Train is bigger than test (e.g. Cleveland: 212 and 46 rows). With more reference rows,
the nearest one is always a bit closer, so comparing against the whole train would
be unfair. In every repetition
we draw a random subsample of train with as many rows as test (without replacement):

    members      = subsample of train (n_test rows)   -> used to fit the generator
    non-members  = test (n_test rows)                 -> never seen by the generator

1. DCR train vs test (point of view of the synthetic rows)
     dcr_train          mean distance from each synthetic row to the closest member
     dcr_test           mean distance from each synthetic row to the closest non-member
     closer_to_train    share of synthetic rows closer to a member than to a non-member
                        (ties count 1/2). About 0.5 = no memorization; near 1 = copies.

2. Membership inference (point of view of the attacker)
     The attacker has the synthetic data and a list of real people, and must guess who
     was in train. Score of a person = minus the distance to the closest synthetic row
     (closer = more likely a member). mia_auc is the ROC AUC of that score separating
     members from non-members: 0.5 = random guessing, 1 = perfect attack.

The repetitions only change the train subsample; the summary gives the mean and std.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

from anonml.anonymization.base import fit_scaler, scale
from anonml.anonymization.synthetic import exact_copies, generated_columns, nearest_distances
from anonml.config import processed_columns


def attack_columns(data_cfg: dict) -> list[str]:
    """Columns compared between synthetic and real rows.

    The generated columns that also exist in the processed splits, in the same order:
    a dropped identifier (e.g. Ulianova `id`) is never compared, and the added binary
    target (Cleveland `num_bin`) is not one of the generated columns.
    Cleveland: the 14 original columns, exactly as generated_columns.
    """
    in_splits = set(processed_columns(data_cfg))
    return [col for col in generated_columns(data_cfg) if col in in_splits]


def synthetic_attacks(
    synthetic: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    data_cfg: dict,
    repetitions: int = 5,
    seed: int = 42,
) -> pd.DataFrame:
    """Run the DCR comparison and the membership inference attack; one row per repetition."""
    columns = attack_columns(data_cfg)
    X_train = train[columns].to_numpy(dtype=float)
    mean, std = fit_scaler(X_train)                       # scaling learned on train only
    Z_train = scale(X_train, mean, std)
    Z_test = scale(test[columns].to_numpy(dtype=float), mean, std)
    Z_synth = scale(synthetic[columns].to_numpy(dtype=float), mean, std)

    rng = np.random.default_rng(seed)
    rows = []
    for rep in range(repetitions):
        # Members: as many train rows as there are test rows.
        idx = rng.choice(len(Z_train), size=len(Z_test), replace=False)
        Z_members = Z_train[idx]

        # 1. DCR: from every synthetic row to the closest member / non-member.
        d_train = nearest_distances(Z_synth, Z_members)
        d_test = nearest_distances(Z_synth, Z_test)
        closer = np.mean(d_train < d_test) + 0.5 * np.mean(d_train == d_test)

        # 2. Membership inference: from every person to the closest synthetic row.
        dist_members = nearest_distances(Z_members, Z_synth)
        dist_non_members = nearest_distances(Z_test, Z_synth)
        y_true = np.r_[np.ones(len(Z_members)), np.zeros(len(Z_test))]
        score = -np.r_[dist_members, dist_non_members]    # closer = higher score
        auc = roc_auc_score(y_true, score)

        rows.append({
            "repetition": rep,
            "dcr_train": float(d_train.mean()),
            "dcr_test": float(d_test.mean()),
            "closer_to_train": float(closer),
            "mia_auc": float(auc),
        })
    return pd.DataFrame(rows)


def summarize_synthetic(
    per_repetition: pd.DataFrame,
    synthetic: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    data_cfg: dict,
) -> dict:
    """Mean and std of every metric over the repetitions, plus exact copies.

    exact_copies_train counts synthetic rows; people_copied counts the train people
    behind them (one person copied 30 times is 30 rows but 1 person). The AUC averages
    over everybody, so a few fully exposed people can hide behind a modest AUC:
    people_copied shows them.

    exact_copies_test is the control: the generator never saw test, so its copies are
    chance matches. It is not expected to be 0 when the columns are mostly discrete
    and some profiles are very common (Ulianova: e.g. 120/80 mm Hg, round heights and
    weights). Only copies of train clearly above the test rate, after normalizing by
    the number of reference rows (train 4,000 vs test 1,500 in Ulianova), point to
    memorization; similar rates point to common profiles.
    """
    summary = {
        "exact_copies_train": exact_copies(synthetic, train, data_cfg),
        "people_copied": people_copied(synthetic, train, data_cfg),
        "exact_copies_test": exact_copies(synthetic, test, data_cfg),
        "repetitions": len(per_repetition),
    }
    for col in ["dcr_train", "dcr_test", "closer_to_train", "mia_auc"]:
        summary[col] = float(per_repetition[col].mean())
        summary[f"{col}_std"] = float(per_repetition[col].std(ddof=0))
    return summary


def people_copied(synthetic: pd.DataFrame, train: pd.DataFrame, data_cfg: dict) -> int:
    """Number of distinct train rows that appear exactly (attack_columns) in the synthetic data.

    For such a person the membership attack is certain: the record is published as is.
    """
    columns = attack_columns(data_cfg)
    synthetic_rows = set(synthetic[columns].astype(float).itertuples(index=False, name=None))
    return sum(row in synthetic_rows for row in
               train[columns].astype(float).itertuples(index=False, name=None))


def membership_distances(
    synthetic: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    data_cfg: dict,
    seed: int = 42,
) -> pd.DataFrame:
    """Distance of every member and non-member to the closest synthetic row (for plots).

    Same draw as the first repetition of synthetic_attacks (same seed): n_test train
    rows as members, the test rows as non-members. Columns: distance, member (True/False).
    The membership attack is a threshold on this distance.
    """
    columns = attack_columns(data_cfg)
    X_train = train[columns].to_numpy(dtype=float)
    mean, std = fit_scaler(X_train)
    Z_train = scale(X_train, mean, std)
    Z_test = scale(test[columns].to_numpy(dtype=float), mean, std)
    Z_synth = scale(synthetic[columns].to_numpy(dtype=float), mean, std)

    idx = np.random.default_rng(seed).choice(len(Z_train), size=len(Z_test), replace=False)
    return pd.DataFrame({
        "distance": np.r_[nearest_distances(Z_train[idx], Z_synth),
                          nearest_distances(Z_test, Z_synth)],
        "member": np.r_[np.ones(len(idx), bool), np.zeros(len(Z_test), bool)],
    })
