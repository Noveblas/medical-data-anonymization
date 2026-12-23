"""Attribute-inference attack: guess the diagnosis (binary target) from the quasi-identifiers.

The target is the binary 0/1 column of the data config (anonml.config.binary_target):
Cleveland: num_bin (heart disease), Ulianova: cardio (cardiovascular disease).

Attacker model: knows the real QIs of a person (e.g. Cleveland: age, sex, trestbps,
chol, fbs) and wants to learn whether that person has the disease. Re-identification
is not needed: if all the records that look like the person have the same diagnosis,
the attacker learns it anyway (the weak point of k-anonymity; l-diversity is about this).

Attack (the same for microaggregated and synthetic data):
    a k-NN classifier on the QIs (scaled with the mean and std of the original train)
    is fitted on the RELEASED data and predicts the target for real people.

The key comparison:
    members      people of the original train (their data was used to build the release)
    non-members  people of the test split (never used)
    - accuracy on members ~ accuracy on non-members: the attacker only learns a general
      trend of the population ("older people are more often ill").
      That is the utility of the data, not a leak about specific people.
    - accuracy on members > non-members (gap > 0): the release reveals the diagnosis
      of the people who are in it.
The baseline is always predicting the most frequent class of the released data.

A small test split (e.g. Cleveland: 46 people) gives noisy accuracies. gap_se is the
standard error of the gap (binomial approximation, sqrt(p(1-p)/n) for each accuracy):
a gap smaller than about 2 * gap_se is not conclusive.

Note on ties: after microaggregation a whole group is at the same distance. Among
records at the same distance, scikit-learn keeps the first ones in file order, so
the result is deterministic but can depend on that order when a group is cut.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.neighbors import KNeighborsClassifier

from anonml.anonymization.base import fit_scaler, scale


def attribute_inference_attack(
    released: pd.DataFrame,
    train: pd.DataFrame,
    test: pd.DataFrame,
    qi: list[str],
    target: str = "num_bin",
    n_neighbors: int = 5,
) -> dict:
    """Fit k-NN on the released data and measure its accuracy on members and non-members.

    target: binary column to guess. The pipeline passes binary_target(data_cfg); the
    default is the Cleveland name.
    """
    mean, std = fit_scaler(train[qi].to_numpy(dtype=float))   # scaling learned on train

    def z(df: pd.DataFrame) -> np.ndarray:
        return scale(df[qi].to_numpy(dtype=float), mean, std)

    model = KNeighborsClassifier(n_neighbors=n_neighbors)
    model.fit(z(released), released[target].to_numpy())

    acc_members = float(np.mean(model.predict(z(train)) == train[target].to_numpy()))
    acc_non_members = float(np.mean(model.predict(z(test)) == test[target].to_numpy()))

    # Baseline: always answer the most frequent class of the released data.
    majority = released[target].mode().iloc[0]
    gap_se = np.sqrt(acc_members * (1 - acc_members) / len(train)
                     + acc_non_members * (1 - acc_non_members) / len(test))
    return {
        "acc_members": acc_members,
        "acc_non_members": acc_non_members,
        "gap": acc_members - acc_non_members,
        "gap_se": float(gap_se),
        "baseline_members": float(np.mean(train[target] == majority)),
        "baseline_non_members": float(np.mean(test[target] == majority)),
    }


def homogeneous_groups(released: pd.DataFrame, labels: np.ndarray, target: str = "num_bin") -> dict:
    """How many microaggregation groups have a single value of the sensitive attribute.

    For a person in such a group, knowing the group is knowing the diagnosis
    (the group is not 2-diverse). target: as in attribute_inference_attack.
    """
    n_values = released[target].groupby(labels).nunique()
    sizes = pd.Series(labels).value_counts()
    homogeneous = n_values[n_values == 1].index
    return {
        "pct_groups_homogeneous": float(100 * len(homogeneous) / len(n_values)),
        "pct_people_homogeneous": float(100 * sizes.loc[homogeneous].sum() / len(labels)),
    }
