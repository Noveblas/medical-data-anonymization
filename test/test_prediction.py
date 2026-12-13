"""Tests for the original-data predictive reference."""

import numpy as np
import pandas as pd
import pytest

from anonml.config import load_config, output_dirs
from anonml.eda.pipeline import prepare_data
from anonml.prediction.evaluate import evaluate_split, grouped_importance, train_spearman
from anonml.prediction.models import features
from anonml.prediction.train import fit_models, load_splits


def test_training_only_and_reproducibility(cfg):
    train = pd.DataFrame({col: np.arange(10) for col in cfg["numeric"]})
    for col in cfg["categorical"]:
        train[col] = cfg["allowed_values"][col][0]
    train["num_bin"] = [0] * 6 + [1] * 4
    train["num"] = train["num_bin"] * 4
    train["row_id"] = np.arange(40, 50)
    x = features(train, cfg)
    assert x.index.tolist() == train["row_id"].tolist()
    assert not {"row_id", "num", "num_bin"}.intersection(x)
    settings = load_config("configs/prediction.yaml")
    models = fit_models(train, cfg, settings)
    val = train.assign(age=1000, cp=99)
    metrics = evaluate_split(models, val, cfg, "val").set_index("model")
    transform = models["logistic"]["transform"].named_transformers_
    np.testing.assert_allclose(transform["numeric"].mean_, train[cfg["numeric"]].mean())
    assert 99 not in transform["category"].categories_[0]
    dummy = metrics.loc["dummy"]
    assert list(dummy[["tn", "fp", "fn", "tp", "n"]]) == [6, 0, 4, 0, 10]
    assert list(dummy[["accuracy", "precision", "recall", "specificity", "f1", "roc_auc"]]) == [
        0.6,
        0,
        0,
        1,
        0,
        0.5,
    ]
    repeated = fit_models(train, cfg, settings)
    for name in models:
        np.testing.assert_array_equal(
            models[name].predict_proba(x), repeated[name].predict_proba(x)
        )


def test_changed_export_rejected(raw_df, tmp_outputs):
    prepare_data(tmp_outputs)
    splits = load_splits(tmp_outputs)
    path = output_dirs(tmp_outputs)["processed"] / "val.csv"
    val = splits["val"]
    val.index = [splits["train"].index[0], *val.index[1:]]
    val.to_csv(path, index_label="row_id")
    with pytest.raises(ValueError, match="overlapping"):
        load_splits(tmp_outputs)


def test_spearman_and_joint_permutation(cfg):
    val = pd.DataFrame({col: np.arange(10) for col in cfg["numeric"]})
    for col in cfg["categorical"]:
        first, second = cfg["allowed_values"][col][:2]
        val[col] = [first, second] * 5
    val["row_id"] = 100 + 2 * np.arange(len(val))
    val["num"] = val["num_bin"] = (val["age"] >= 5).astype(int)
    val["chol"] = 100 - val["age"]
    corr, pairs = train_spearman(val, cfg)
    assert set(corr) == set(cfg["numeric"]) | {"sex", "fbs", "exang"}
    assert pairs.set_index(["feature_1", "feature_2"]).loc[("age", "chol"), "rho"] == pytest.approx(
        -1
    )

    class CheckedModel:
        classes_ = (0, 1)

        def predict_proba(self, x):
            np.testing.assert_array_equal(x["age"] + x["chol"], 100)
            np.testing.assert_array_equal(x["ca"], val["ca"])
            np.testing.assert_array_equal(x.index, val["row_id"])
            positive = x["age"].to_numpy() / 10
            return np.column_stack((1 - positive, positive))

    models = {"logistic": CheckedModel(), "forest": CheckedModel()}
    settings = load_config("configs/prediction.yaml")
    importance = grouped_importance(models, val, cfg, settings, [("age", "chol")])
    assert list(importance["group"]) == ["age + chol"] * 2
    assert (importance["mean"] > 0).all()
    assert importance.loc[0, "mean"] == importance.loc[1, "mean"]
    assert grouped_importance(models, val, cfg, settings, []).empty
