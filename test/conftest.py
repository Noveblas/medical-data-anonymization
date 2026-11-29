"""Shared test fixtures.

Tests that need the real Cleveland file are skipped if it is not in data/raw/
(each team member downloads it, see data/README.md). The other tests use small
synthetic files written to a temporary folder.
"""
from __future__ import annotations

import copy

import matplotlib
import pytest

matplotlib.use("Agg")  # no windows during tests

from anonml.config import load_config, resolve_path
from anonml.data import load_raw

DATA_CONFIG = "configs/data.yaml"


@pytest.fixture
def cfg() -> dict:
    """A fresh copy of the real data config (tests may modify it)."""
    return copy.deepcopy(load_config(DATA_CONFIG))


@pytest.fixture
def raw_df(cfg):
    """The real raw dataset, or skip the test if the file is not available."""
    if not resolve_path(cfg["raw_file"]).exists():
        pytest.skip("Raw Cleveland file not found in data/raw/ (see data/README.md)")
    return load_raw(cfg)


@pytest.fixture
def tmp_outputs(cfg, tmp_path):
    """Real config with every output folder redirected to a temporary folder."""
    cfg["output"] = {
        "processed_dir": str(tmp_path / "processed"),
        "figures_dir": str(tmp_path / "figures"),
        "tables_dir": str(tmp_path / "tables"),
    }
    return cfg


# A tiny synthetic dataset with the same format as the raw file:
# no header, comma separated, '?' for missing values.
TINY_ROWS = [
    "50,1,140,0",
    "60,0,?,1",
    "40,1,120,3",
    "55,0,130,0",
    "65,1,150,2",
    "45,0,125,0",
]


@pytest.fixture
def tiny_cfg(tmp_path) -> dict:
    """Config pointing to a small synthetic raw file (4 columns, 6 rows, 1 missing)."""
    raw = tmp_path / "tiny.data"
    raw.write_text("\n".join(TINY_ROWS) + "\n", encoding="utf-8")
    return {
        "name": "tiny",
        "raw_file": str(raw),
        "columns": ["age", "sex", "trestbps", "num"],
        "header": None,
        "na_values": ["?"],
        "expected": {"rows": 6, "columns": 4, "sha256": None},
        "allowed_values": {"sex": [0, 1], "num": [0, 1, 2, 3, 4]},
        "target": "num",
        "binarize_target": {"enabled": True, "threshold": 0, "new_name": "num_bin"},
        "drop_identifiers": [],
        "quasi_identifiers": ["age", "sex"],
        "sensitive": ["num"],
        "numeric": ["age", "trestbps"],
        "categorical": ["sex"],
        "missing_strategy": {"trestbps": "median"},
        "split": {"train": 0.5, "val": 0.25, "test": 0.25},
        "stratify": None,
        "seed": 0,
        "output": {"processed_dir": str(tmp_path / "p")},
    }
