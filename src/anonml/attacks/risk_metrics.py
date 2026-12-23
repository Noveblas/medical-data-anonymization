"""Group reconstruction and simple re-identification risk numbers.

The released microaggregated files (kmeans_k*.csv, mdav_k*.csv) do not say which
group each record belongs to. After microaggregation, however, every member of a
group has exactly the same values in the numeric QIs (the group mean), so the groups
can be rebuilt by grouping the records that share those values.

Small risk: two different groups could end up with exactly the same means. They
would then be merged into one bigger group. check_groups() looks for the signs of
that (a categorical QI that is not constant inside a rebuilt group, or a group count
that does not match the one logged in results/experiments.csv).

The attack pipeline groups on the numeric AND the categorical QIs, so two groups with
the same means but a different mode stay apart (seen in Ulianova mdav_k3). Groups with
exactly the same released QIs cannot be told apart by an attacker: they are counted as
one equivalence class (of size >= 2k).
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def qi_types(data_cfg: dict) -> tuple[list[str], list[str]]:
    """Split the quasi-identifiers of the data config into (numeric, categorical).

    The types come from the `numeric` and `categorical` lists of the config.
    E.g. Cleveland: (age, trestbps, chol) and (sex, fbs);
         Ulianova:  (age, height, weight) and (gender).
    """
    qi = data_cfg["quasi_identifiers"]
    numeric_qi = [col for col in qi if col in data_cfg["numeric"]]
    categorical_qi = [col for col in qi if col in data_cfg["categorical"]]
    return numeric_qi, categorical_qi


def reconstruct_groups(released: pd.DataFrame, numeric_qi: list[str]) -> np.ndarray:
    """Group label (0, 1, 2, ...) of every row: rows with identical numeric QIs share a label.

    numeric_qi: the numeric QIs of the data config (first output of qi_types).
    The values are compared exactly (they were written by the same code, so the
    members of a group have the same floats in the CSV).
    """
    # ngroup() numbers the distinct value combinations in sorted order.
    return released.groupby(numeric_qi, sort=True).ngroup().to_numpy()


def check_groups(
    released: pd.DataFrame,
    labels: np.ndarray,
    categorical_qi: list[str],
    k: int | None = None,
    expected_groups: int | None = None,
) -> None:
    """Raise ValueError if the rebuilt groups cannot be the real ones.

    - A categorical QI (e.g. Cleveland: sex, fbs; Ulianova: gender) was replaced by
      the group mode, so it must be
      constant inside every real group. If it is not, two groups were merged.
    - Every group must have at least k records (k-anonymity).
    - If the number of groups is known (results/experiments.csv), it must match.
    """
    for col in categorical_qi:
        n_values = released[col].groupby(labels).nunique()
        if (n_values > 1).any():
            raise ValueError(f"'{col}' is not constant inside some rebuilt groups: "
                             "two different groups probably have the same means")
    sizes = np.bincount(labels)
    if k is not None and sizes.min() < k:
        raise ValueError(f"A rebuilt group has {sizes.min()} records, fewer than k = {k}")
    if expected_groups is not None and len(sizes) != expected_groups:
        raise ValueError(f"{len(sizes)} groups rebuilt, but {expected_groups} expected")
