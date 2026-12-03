"""Stratified train / validation / test split."""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split


def split_data(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split into train, val and test keeping the class proportions of `stratify`.

    Done in two steps with scikit-learn:
        1. train  vs  (val + test)
        2. val    vs  test   (from the second part)
    The original row index is kept, so we can always trace a record back to the
    raw file (needed later to evaluate re-identification attacks).
    """
    fractions = cfg["split"]
    seed = cfg["seed"]
    strat_col = cfg.get("stratify")

    def labels(part: pd.DataFrame):
        return part[strat_col] if strat_col else None

    rest_fraction = fractions["val"] + fractions["test"]
    train, rest = train_test_split(
        df, test_size=rest_fraction, stratify=labels(df), random_state=seed
    )
    # Share of `rest` that goes to test (e.g. 0.15 / 0.30 = 0.5).
    test_share = fractions["test"] / rest_fraction
    val, test = train_test_split(
        rest, test_size=test_share, stratify=labels(rest), random_state=seed
    )
    return train.sort_index(), val.sort_index(), test.sort_index()


def split_summary(splits: dict[str, pd.DataFrame], strat_col: str | None) -> pd.DataFrame:
    """Rows per split and, if available, the share of the positive class."""
    rows = []
    for name, part in splits.items():
        row = {"split": name, "rows": len(part)}
        if strat_col:
            row[f"{strat_col}_rate"] = round(part[strat_col].mean(), 3)
        rows.append(row)
    return pd.DataFrame(rows)
