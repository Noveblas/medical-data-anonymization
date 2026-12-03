"""Tests for the EDA tables, the pre-anonymization privacy analysis and the full run."""
from __future__ import annotations

from functools import wraps

import pandas as pd

from anonml.eda import pipeline, plots, privacy, profiling
from anonml.eda.pipeline import run_eda

# Six records; QI = (age, sex). Classes: (50,1) x3, (60,0) x2, (70,1) x1.
TOY = pd.DataFrame({
    "age": [50, 50, 50, 60, 60, 70],
    "sex": [1, 1, 1, 0, 0, 1],
    "num_bin": [0, 1, 0, 1, 1, 0],
})


def test_class_sizes_and_min_k():
    sizes = privacy.class_sizes(TOY, ["age", "sex"])
    assert sorted(sizes.tolist()) == [1, 2, 3]
    summary = privacy.privacy_summary(TOY, ["age", "sex"], k_values=[2, 3])
    assert summary["min_k"] == 1
    assert summary["n_classes"] == 3
    assert summary["pct_unique"] == round(100 * 1 / 6, 2)
    assert summary["pct_below_k2"] == round(100 * 1 / 6, 2)   # only the unique record
    assert summary["pct_below_k3"] == round(100 * 3 / 6, 2)   # classes of size 1 and 2


def test_uniqueness_never_decreases_with_more_qi(raw_df, cfg):
    table = privacy.privacy_by_qi_prefix(raw_df, cfg["quasi_identifiers"], [3, 5, 10])
    assert table["pct_unique"].is_monotonic_increasing
    assert len(table) == len(cfg["quasi_identifiers"])


def test_class_size_distribution_counts_every_record():
    dist = privacy.class_size_distribution(TOY, ["age", "sex"])
    assert dist["n_records"].sum() == len(TOY)


def test_iqr_outliers():
    df = pd.DataFrame({"x": [10, 11, 12, 13, 14, 100]})
    table = profiling.outliers_iqr(df, ["x"], factor=1.5)
    assert table.loc[0, "n_outliers"] == 1
    records = profiling.outlier_records(df, ["x"], factor=1.5)
    assert records["value"].tolist() == [100]


def test_target_rate_by_category():
    table = profiling.target_rate_by_category(TOY, ["sex"], "num_bin")
    rate = dict(zip(table["value"], table["pct_num_bin_1"]))
    assert rate == {0: 100.0, 1: 25.0}


def test_supervised_eda_uses_original_train_rows(tiny_cfg, tmp_outputs, monkeypatch):
    tiny_cfg["output"] = tmp_outputs["output"]
    tiny_cfg["missing_strategy"] = {"trestbps": "drop"}
    train_frames = []

    def split_with_missing_train_value(df, cfg):
        train = df.loc[[0, 1, 3]]
        train_frames.append(train)
        return train, df.loc[[2]], df.loc[[4, 5]]

    def check_train_input(function):
        @wraps(function)
        def checked(df, *args, **kwargs):
            pd.testing.assert_frame_equal(df, train_frames[0])
            return function(df, *args, **kwargs)

        return checked

    monkeypatch.setattr(pipeline, "split_data", split_with_missing_train_value)
    for module, name in (
        (profiling, "correlation_matrix"),
        (profiling, "target_rate_by_category"),
        (plots, "plot_numeric_distributions"),
        (plots, "plot_numeric_boxplots"),
        (plots, "plot_categorical_counts"),
    ):
        monkeypatch.setattr(module, name, check_train_input(getattr(module, name)))

    summary = run_eda(tiny_cfg)

    assert len(train_frames) == 1
    assert summary["tables"]["split_summary"].loc[0, "rows"] == 2  # after dropping the missing row
    assert summary["privacy"]["n_records"] == 6
    assert summary["tables"]["column_profile"]["n_missing"].sum() == 1


def test_full_eda_run_writes_outputs(raw_df, tmp_outputs):
    """Smoke test: the whole phase runs and writes processed data, tables and figures."""
    summary = run_eda(tmp_outputs)
    dirs = summary["dirs"]
    assert {p.name for p in dirs["processed"].iterdir()} >= {"train.csv", "val.csv", "test.csv"}
    assert len(list(dirs["tables"].glob("*.csv"))) == len(summary["tables"])
    assert len(list(dirs["figures"].glob("*.png"))) == len(summary["figures"])
    assert summary["privacy"]["min_k"] >= 1
