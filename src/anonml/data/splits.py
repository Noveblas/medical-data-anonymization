"""Optional subsample and stratified train / validation / test split."""
from __future__ import annotations

import pandas as pd
from sklearn.model_selection import train_test_split


def subsample(df: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Keep a random, stratified subset of n rows if the config has `subsample`.

    Config: subsample: {n: 10000, seed: 42, stratify: cardio}
    (seed defaults to cfg["seed"]; without stratify the draw is not stratified).
    Used for big datasets (e.g. Ulianova, 70,000 rows) so the later steps run
    in a reasonable time. It learns nothing from the data: it only picks rows.
    The same seed always gives the same rows, and the original row index is
    kept (rows are returned in index order). If the key is missing or
    n >= number of rows, all rows are returned unchanged.
    """
    opts = cfg.get("subsample")
    if not opts or opts["n"] >= len(df):
        return df
    strat_col = opts.get("stratify")
    sample, _ = train_test_split(
        df,
        train_size=opts["n"],
        stratify=df[strat_col] if strat_col else None,
        random_state=opts.get("seed", cfg["seed"]),
    )
    return sample.sort_index()


def is_row_counts(sizes: dict) -> bool:
    """True if the split is given as numbers of rows (integers) instead of fractions."""
    values = [sizes["train"], sizes["val"], sizes["test"]]
    return all(isinstance(v, int) and not isinstance(v, bool) for v in values)


def split_data(df: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Split into train, val and test keeping the class proportions of `stratify`.

    `split` in the config is either fractions that add up to 1 (Cleveland:
    0.70 / 0.15 / 0.15) or numbers of rows that add up to the number of rows
    (Ulianova: 4000 / 1500 / 1500, after the subsample of 7000).

    Done in two steps with scikit-learn:
        1. train  vs  (val + test)
        2. val    vs  test   (from the second part)
    The original row index is kept, so we can always trace a record back to the
    raw file (needed later to evaluate re-identification attacks).
    """
    sizes = cfg["split"]
    seed = cfg["seed"]
    strat_col = cfg.get("stratify")

    def labels(part: pd.DataFrame):
        return part[strat_col] if strat_col else None

    if is_row_counts(sizes):
        # Numbers of rows (e.g. Ulianova 4000 / 1500 / 1500): they must use every row.
        total = sizes["train"] + sizes["val"] + sizes["test"]
        if total != len(df):
            raise ValueError(f"Split row counts add up to {total}, but the data has {len(df)} rows")
        rest_size = sizes["val"] + sizes["test"]
        test_size = sizes["test"]
    else:
        # Fractions (e.g. Cleveland 0.70 / 0.15 / 0.15).
        rest_size = sizes["val"] + sizes["test"]
        # Share of `rest` that goes to test (e.g. 0.15 / 0.30 = 0.5).
        test_size = sizes["test"] / rest_size
    train, rest = train_test_split(
        df, test_size=rest_size, stratify=labels(df), random_state=seed
    )
    val, test = train_test_split(
        rest, test_size=test_size, stratify=labels(rest), random_state=seed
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
