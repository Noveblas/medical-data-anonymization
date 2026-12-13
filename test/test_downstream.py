"""Batch-level invariants for the fixed Cleveland comparison."""

import numpy as np
import pandas as pd
import pytest

from anonml.config import load_config
from anonml.utility import downstream


@pytest.fixture
def batch(tmp_path, cfg, monkeypatch):
    cfg["output"]["processed_dir"] = str(tmp_path / "processed")
    cfg["output"]["tables_dir"] = str(tmp_path / "tables")
    cfg["output"]["figures_dir"] = str(tmp_path / "figures")
    processed = tmp_path / "processed" / "cleveland"
    released = tmp_path / "released" / "cleveland"
    processed.mkdir(parents=True)
    released.mkdir(parents=True)
    monkeypatch.setattr(downstream, "resolve_path", lambda _: released.parent)
    ids = np.arange(303)
    frame = pd.DataFrame(
        {col: cfg["allowed_values"].get(col, [0])[0] for col in cfg["columns"]},
        index=pd.Index(ids, name="row_id"),
    )
    frame["age"] = 30 + ids
    frame["num"] = frame["num_bin"] = ids % 2
    train = frame.iloc[:212]
    for name, part in zip(
        ("train", "val", "test"), (train, frame.iloc[212:257], frame.iloc[257:]), strict=True
    ):
        part.to_csv(processed / f"{name}.csv")
    for family in ("kmeans", "mdav"):
        for k in (3, 5, 10):
            train.iloc[::-1].to_csv(released / f"{family}_k{k}.csv")
    for name in downstream.SYNTHETIC:
        train.iloc[[1, 0, 1], ::-1].to_csv(released / f"{name}.csv", index=False)
    return cfg, released


def test_batch_comparison(batch):
    cfg, _ = batch
    settings = load_config("configs/prediction.yaml")
    settings["models"]["forest"]["n_estimators"] = 2
    audit, test, plot = downstream.run_comparison(cfg, settings)
    row = audit.set_index("scenario").loc["qwen_a"]
    assert (row.n_train, row.exact_train_matches, row.distinct_matches, row.duplicate_excess) == (
        3,
        3,
        2,
        1,
    )
    assert len(test) == 33 and set(test.n_test) == {46} and plot.is_file()
    assert (test[["tn", "fp", "fn", "tp"]].sum(axis=1) == 46).all()
    for metric in downstream.METRICS:
        original = test[test.scenario == "original"].set_index("model")[metric]
        np.testing.assert_allclose(test[f"delta_{metric}"], test[metric] - test.model.map(original))


def test_changed_non_anonymized_value(batch):
    cfg, released = batch
    path = released / "mdav_k3.csv"
    frame = pd.read_csv(path)
    frame.loc[0, "thalach"] += 1
    frame.to_csv(path, index=False)
    with pytest.raises(ValueError, match="mdav_k3"):
        downstream.load_batch(cfg)
