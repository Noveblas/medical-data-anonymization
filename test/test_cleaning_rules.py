"""Tests for the optional cleaning rules (derived, valid_ranges, drop_if),
the cleaning report and the optional subsample.

All tests use small invented DataFrames, except the last one, which reads the
real Ulianova file only if it is in data/raw/ (it is never modified).
"""
from __future__ import annotations

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest

from anonml.config import resolve_path
from anonml.data import add_derived, clean, clean_with_report, load_raw, subsample, validate_raw
from anonml.eda import plots
from anonml.eda.pipeline import run_eda

ULIANOVA_COLUMNS = ["id", "age", "gender", "height", "weight", "ap_hi", "ap_lo",
                    "cholesterol", "gluc", "smoke", "alco", "active", "cardio"]


def rules_cfg(**extra) -> dict:
    """Minimal config for clean(): target already binary, no binarization."""
    cfg = {"target": "cardio", "binarize_target": {"enabled": False}, "drop_identifiers": []}
    cfg.update(extra)
    return cfg


# --- derived ---------------------------------------------------------------------


def test_derived_floor_gives_whole_years_as_int64():
    df = pd.DataFrame({"age": [18393, 20228, 365 * 50 + 13], "cardio": [0, 1, 0]})
    cfg = rules_cfg(derived={"age": {"from": "age", "divide_by": 365.25, "floor": True}})
    out = add_derived(df, cfg)
    # 18393 / 365.25 = 50.36 -> 50 ; 20228 / 365.25 = 55.38 -> 55 ; 18263 / 365.25 = 50.002 -> 50
    assert out["age"].tolist() == [50, 55, 50]
    assert out["age"].dtype == np.int64
    assert list(out.columns) == ["age", "cardio"]  # replaced, not added
    assert df["age"].tolist() == [18393, 20228, 18263]  # input not modified


def test_derived_with_new_name_adds_a_column():
    df = pd.DataFrame({"weight": [70.0, 81.0], "cardio": [0, 1]})
    cfg = rules_cfg(derived={"weight_t": {"from": "weight", "divide_by": 1000}})
    out = add_derived(df, cfg)
    assert out["weight_t"].tolist() == [0.07, 0.081]
    assert out["weight"].tolist() == [70.0, 81.0]


def test_derived_floor_with_missing_value_stays_float():
    df = pd.DataFrame({"age": [7305.0, np.nan], "cardio": [0, 1]})
    out = add_derived(df, rules_cfg(derived={"age": {"from": "age", "divide_by": 365.25, "floor": True}}))
    assert out["age"].iloc[0] == 20.0
    assert np.isnan(out["age"].iloc[1])


# --- valid_ranges and drop_if ----------------------------------------------------


def test_valid_ranges_drop_values_outside_inclusive_bounds():
    df = pd.DataFrame({"ap_hi": [80, 79, 250, 251, 120], "cardio": [0, 1, 0, 1, 0]})
    out = clean(df, rules_cfg(valid_ranges={"ap_hi": [80, 250]}))
    assert out["ap_hi"].tolist() == [80, 250, 120]  # the bounds themselves are kept
    assert out.index.tolist() == [0, 2, 4]          # original index kept (-> row_id)


def test_valid_ranges_keep_missing_values():
    df = pd.DataFrame({"weight": [70.0, np.nan, 500.0], "cardio": [0, 1, 0]})
    out = clean(df, rules_cfg(valid_ranges={"weight": [30, 200]}))
    assert out.index.tolist() == [0, 1]


def test_drop_if_compares_two_columns():
    df = pd.DataFrame({"ap_hi": [120, 80, 140], "ap_lo": [80, 120, 140], "cardio": [0, 1, 1]})
    out = clean(df, rules_cfg(drop_if=[["ap_lo", ">", "ap_hi"]]))
    assert out.index.tolist() == [0, 2]  # equal values are not "greater than"


@pytest.mark.parametrize("op, kept", [
    (">", [0, 1]), (">=", [0]), ("<", [1, 2]), ("<=", [2]), ("==", [0, 2]), ("!=", [1]),
])
def test_drop_if_operators_with_a_number(op, kept):
    df = pd.DataFrame({"x": [1, 2, 3], "cardio": [0, 1, 0]})
    out = clean(df, rules_cfg(drop_if=[["x", op, 2]]))
    assert out.index.tolist() == kept


def test_rules_run_after_derived():
    """The range is written in years, so it must be applied after days -> years."""
    df = pd.DataFrame({"age": [365.25 * 30, 365.25 * 80], "cardio": [0, 1]})
    cfg = rules_cfg(derived={"age": {"from": "age", "divide_by": 365.25, "floor": True}},
                    valid_ranges={"age": [18, 70]})
    assert clean(df, cfg)["age"].tolist() == [30]


# --- cleaning report -------------------------------------------------------------


def test_cleaning_report_counts_each_rule():
    df = pd.DataFrame({
        "id":    [1, 2, 3, 4, 5, 6, 7, 8],
        "ap_hi": [120, 120, 300, 120, 130, 50, 110, 140],
        "ap_lo": [80, 80, 80, 90, 150, 40, 70, 90],
        "cardio": [0, 0, 1, 1, 0, 1, 0, 1],
    })
    # Rows 0 and 1 differ only by id -> duplicates once id is dropped.
    cfg = rules_cfg(
        drop_identifiers=["id"],
        valid_ranges={"ap_hi": [80, 250], "ap_lo": [40, 160]},
        drop_if=[["ap_lo", ">", "ap_hi"]],
    )
    out, report = clean_with_report(df, cfg)

    removed = {(r["step"], r["rule"]): r["rows_removed"] for r in report}
    assert removed == {
        ("raw", "rows read from the raw file"): 0,
        ("drop_identifiers", "columns: id"): 0,
        ("duplicates", "exact duplicated rows"): 1,      # row 1
        ("valid_range", "ap_hi in [80, 250]"): 2,        # rows 2 (300) and 5 (50)
        ("valid_range", "ap_lo in [40, 160]"): 0,
        ("drop_if", "ap_lo > ap_hi"): 1,                 # row 4 (150 > 130)
    }
    assert [r["rows_after"] for r in report] == [8, 8, 7, 5, 5, 4]
    assert out.index.tolist() == [0, 3, 6, 7]
    assert "id" not in out.columns
    pd.testing.assert_frame_equal(out, clean(df, cfg))  # clean() returns the same frame


def test_cleveland_style_report_has_no_extra_rules(raw_df, cfg):
    out, report = clean_with_report(raw_df, cfg)
    assert [r["step"] for r in report] == ["raw", "drop_identifiers", "duplicates"]
    assert report[-1]["rows_after"] == len(out) == 303
    assert "num_bin" in out.columns


# --- subsample -------------------------------------------------------------------


def _imbalanced(n_rows: int = 200) -> pd.DataFrame:
    # 30 % positives; the index starts at 1000 to check that it is kept.
    labels = [1 if i % 10 < 3 else 0 for i in range(n_rows)]
    return pd.DataFrame({"x": range(n_rows), "cardio": labels}, index=range(1000, 1000 + n_rows))


def test_subsample_is_deterministic_stratified_and_keeps_index():
    df = _imbalanced()
    cfg = {"seed": 0, "subsample": {"n": 50, "seed": 42, "stratify": "cardio"}}
    first, second = subsample(df, cfg), subsample(df, cfg)

    assert len(first) == 50
    assert first.index.tolist() == second.index.tolist()           # same seed -> same rows
    assert first.index.is_monotonic_increasing                     # sorted by original index
    assert set(first.index) <= set(df.index)                       # original row numbers
    pd.testing.assert_frame_equal(first, df.loc[first.index])      # rows not altered
    # Class rate preserved within one row: 30 % of 50 = 15 positives.
    assert abs(first["cardio"].sum() - 0.3 * 50) <= 1

    other = subsample(df, {"seed": 0, "subsample": {"n": 50, "seed": 7, "stratify": "cardio"}})
    assert other.index.tolist() != first.index.tolist()


def test_subsample_without_key_or_with_large_n_keeps_all_rows():
    df = _imbalanced(20)
    assert subsample(df, {"seed": 0}) is df
    assert subsample(df, {"seed": 0, "subsample": {"n": 20}}) is df
    assert subsample(df, {"seed": 0, "subsample": {"n": 500, "stratify": "cardio"}}) is df


def test_subsample_seed_defaults_to_config_seed():
    df = _imbalanced()
    a = subsample(df, {"seed": 3, "subsample": {"n": 40}})
    b = subsample(df, {"seed": 3, "subsample": {"n": 40, "seed": 3}})
    assert a.index.tolist() == b.index.tolist()


# --- EDA with a binary target (target == target_bin) -----------------------------


def test_plot_target_with_binary_target_draws_one_chart():
    df = pd.DataFrame({"cardio": [0, 1, 1, 0, 1]})
    fig = plots.plot_target(df, "cardio", "cardio")
    assert len(fig.axes) == 1
    plt.close(fig)


def _write_ulianova_like_file(path, n_rows: int = 60) -> None:
    """Invented file with the Ulianova format: header row, ';' separator, age in days."""
    rng = np.random.default_rng(0)
    rows = []
    for i in range(n_rows):
        ap_hi = int(rng.integers(100, 160))
        rows.append([
            i, int(rng.integers(30, 65) * 365.25 + rng.integers(0, 300)), int(rng.integers(1, 3)),
            int(rng.integers(150, 190)), float(rng.integers(55, 100)), ap_hi, ap_hi - 40,
            int(rng.integers(1, 4)), int(rng.integers(1, 4)), int(rng.integers(0, 2)),
            int(rng.integers(0, 2)), int(rng.integers(0, 2)), i % 2,
        ])
    rows[1][5] = 400                      # ap_hi out of range
    rows[2][6] = rows[2][5] + 1           # ap_lo > ap_hi (still inside the ap_lo range)
    rows[3] = [3] + rows[4][1:]           # duplicate of row 4 except the id
    lines = [";".join(ULIANOVA_COLUMNS)] + [";".join(str(v) for v in row) for row in rows]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_run_eda_on_ulianova_like_file(tmp_path):
    raw = tmp_path / "cardio_tiny.csv"
    _write_ulianova_like_file(raw)
    cfg = {
        "name": "ulianova_tiny",
        "raw_file": str(raw),
        "columns": list(ULIANOVA_COLUMNS),
        "header": 0,
        "separator": ";",
        "expected": {"rows": 60, "columns": 13, "sha256": None},
        "target": "cardio",
        "binarize_target": {"enabled": False},
        "drop_identifiers": ["id"],
        "derived": {"age": {"from": "age", "divide_by": 365.25, "floor": True}},
        "valid_ranges": {"ap_hi": [80, 250], "ap_lo": [40, 160]},
        "drop_if": [["ap_lo", ">", "ap_hi"]],
        "subsample": {"n": 40, "seed": 42, "stratify": "cardio"},
        "quasi_identifiers": ["age", "gender", "height", "weight"],
        "sensitive": ["cardio"],
        "numeric": ["age", "height", "weight", "ap_hi", "ap_lo"],
        "categorical": ["gender", "cholesterol", "gluc", "smoke", "alco", "active"],
        "missing_strategy": {},
        "split": {"train": 0.70, "val": 0.15, "test": 0.15},
        "stratify": "cardio",
        "seed": 42,
        "eda": {"k_values": [3, 5]},
        "output": {key: str(tmp_path / key) for key in ("processed_dir", "figures_dir", "tables_dir")},
    }
    summary = run_eda(cfg)
    tables = summary["tables"]

    steps = tables["cleaning_steps"].set_index("rule")["rows_removed"].to_dict()
    assert steps["exact duplicated rows"] == 1
    assert steps["ap_hi in [80, 250]"] == 1
    assert steps["ap_lo > ap_hi"] == 1
    assert steps["random sample of n=40"] == 60 - 3 - 40
    assert (summary["dirs"]["tables"] / "cleaning_steps.csv").exists()

    # The target is not repeated, and everything after the subsample has 40 rows.
    assert tables["target_distribution"]["column"].unique().tolist() == ["cardio"]
    assert tables["split_summary"]["rows"].sum() == 40
    assert summary["privacy"]["n_records"] == 40
    assert tables["column_profile"].query("column == 'cardio'")["type"].item() == "target"
    assert "id" not in tables["column_profile"]["column"].tolist()

    train = pd.read_csv(summary["dirs"]["processed"] / "train.csv")
    assert list(train.columns) == ["row_id"] + ULIANOVA_COLUMNS[1:]
    assert train["age"].between(30, 65).all()  # whole years, not days


# --- Real Ulianova file (optional) -----------------------------------------------

REAL_ULIANOVA = resolve_path("data/raw/cardio_train.csv")


@pytest.mark.skipif(not REAL_ULIANOVA.exists(), reason="data/raw/cardio_train.csv not found")
def test_real_ulianova_file_loads_and_cleans():
    cfg = {
        "raw_file": "data/raw/cardio_train.csv",
        "columns": list(ULIANOVA_COLUMNS),
        "header": 0,
        "separator": ";",
        "expected": {"rows": 70000, "columns": 13, "sha256": None},
        "target": "cardio",
        "binarize_target": {"enabled": False},
        "drop_identifiers": ["id"],
        "derived": {"age": {"from": "age", "divide_by": 365.25, "floor": True}},
        "valid_ranges": {"ap_hi": [80, 250], "ap_lo": [40, 160],
                         "height": [120, 220], "weight": [30, 200]},
        "drop_if": [["ap_lo", ">", "ap_hi"]],
    }
    raw = load_raw(cfg)
    report = validate_raw(raw, cfg)
    assert report["rows"] == 70000 and report["columns"] == 13

    out, steps = clean_with_report(raw, cfg)
    assert 0 < len(out) < len(raw)
    assert sum(s["rows_removed"] for s in steps) == len(raw) - len(out)
    assert out["age"].dtype == np.int64
    assert out["age"].between(25, 70).all()  # years, not days
    assert "id" not in out.columns
    assert out["ap_hi"].between(80, 250).all() and (out["ap_lo"] <= out["ap_hi"]).all()
