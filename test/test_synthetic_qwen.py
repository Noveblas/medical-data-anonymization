"""Tests for the Qwen3 generator (high level) without downloading any model.

The text helpers and prompts are tested directly; the generation loop with a fake
language model; the reuse of the LoRA adapter with a fake training function; and the
pipeline with fake generators. One optional test uses the real Qwen3; it only runs with
RUN_SLOW_TESTS=1 and a GPU.
"""
from __future__ import annotations

import os

import pandas as pd
import pytest
from test_synthetic import COLUMNS, _gpu_available, fake_records

from anonml.anonymization import pipeline, synthetic


@pytest.fixture
def train() -> pd.DataFrame:
    return fake_records(40)


def write_splits(cfg: dict, train: pd.DataFrame) -> None:
    """Write train.csv and val.csv where load_train and the LoRA code look for them."""
    folder = synthetic.output_dirs(cfg)["processed"]
    folder.mkdir(parents=True, exist_ok=True)
    train.to_csv(folder / "train.csv", index=False)
    fake_records(12, seed=1).to_csv(folder / "val.csv", index=False)


# --- Rows as text --------------------------------------------------------------------

def test_row_to_text_and_parse_round_trip(train):
    row = train.iloc[0]
    text = synthetic.row_to_text(row, COLUMNS)
    assert text.startswith(f"age is {int(row['age'])}, sex is ")
    assert ".0" not in text.replace(f"oldpeak is {row['oldpeak']:g}", "")   # 63, not 63.0
    rows, unreadable = synthetic.parse_rows(text, COLUMNS)
    assert unreadable == 0
    assert rows == [{c: float(row[c]) for c in COLUMNS}]


def test_parse_rows_any_order_and_garbage(train):
    row = train.iloc[3]
    shuffled = synthetic.row_to_text(row, list(reversed(COLUMNS)))
    text = "\n".join([
        "Here are the patients:",                        # garbage
        "1. " + shuffled,                                # other order, extra words: a row
        "",                                              # blank line: ignored
        synthetic.row_to_text(row, COLUMNS[:-1]),        # num missing: unreadable
        "age is 50, sex is male",                        # not a number: unreadable
    ])
    rows, unreadable = synthetic.parse_rows(text, COLUMNS)
    assert rows == [{c: float(row[c]) for c in COLUMNS}]
    assert unreadable == 3


def test_parse_rows_reads_negative_and_decimal_values():
    text = ", ".join(f"{c} is 1" for c in COLUMNS).replace("oldpeak is 1", "oldpeak is -0.5")
    rows, _ = synthetic.parse_rows(text, COLUMNS)
    assert rows[0]["oldpeak"] == -0.5


# --- Example rows and prompts --------------------------------------------------------

def test_select_example_rows_is_deterministic(train):
    rows, ids = synthetic.select_example_rows(train, 10, 42)
    again, ids_again = synthetic.select_example_rows(train, 10, 42)
    assert ids == ids_again and rows.equals(again)
    assert len(set(ids)) == 10
    assert ids == rows["row_id"].tolist()


def test_prompt_c_has_no_real_row_and_a_has_exactly_the_examples(cfg, train):
    examples, _ = synthetic.select_example_rows(train, 10, 42)
    prompt_c = synthetic.build_prompt("c", cfg, 5)
    prompt_a = synthetic.build_prompt("a", cfg, 5, examples)
    real_texts = [synthetic.row_to_text(row, COLUMNS) for _, row in train.iterrows()]
    assert not any(text in prompt_c for text in real_texts)
    shown = [text for text in real_texts if text in prompt_a]
    assert sorted(shown) == sorted(synthetic.row_to_text(r, COLUMNS) for _, r in examples.iterrows())
    assert prompt_a.startswith(prompt_c)                 # (a) = (c) + examples
    for col in COLUMNS:                                  # every column is described
        assert f"- {col}: " in prompt_c


def test_no_prompt_contains_row_id(cfg, train):
    examples, _ = synthetic.select_example_rows(train, 10, 42)
    for variant in ("c", "a", "b"):
        assert "row_id" not in synthetic.build_prompt(variant, cfg, 5, examples)
    assert synthetic.build_prompt("b", cfg, 5) == synthetic.LORA_PREFIX


def test_unknown_variant_fails(cfg):
    with pytest.raises(ValueError):
        synthetic.build_prompt("x", cfg, 5)


# --- Generation loop with a fake language model --------------------------------------

def fake_llm(monkeypatch, answer):
    """Replace the model by `answer(prompt, chat, n_sequences) -> list of texts`; record calls."""
    calls = []
    monkeypatch.setattr(synthetic, "load_qwen", lambda *args, **kwargs: (None, None, "cpu"))

    def complete(tok, model, device, prompt, chat, n_sequences, seed, **sampling):
        calls.append({"prompt": prompt, "chat": chat, "n_sequences": n_sequences,
                      "seed": seed})
        return answer(prompt, chat, n_sequences)

    monkeypatch.setattr(synthetic, "qwen_complete", complete)
    return calls


SAMPLING = {"model": "fake", "rows_per_call": 5, "temperature": 0.7, "top_p": 0.8,
            "top_k": 20, "max_new_tokens": 500}


def test_qwen_generate_c_until_enough_rows(cfg, train, monkeypatch):
    line = synthetic.row_to_text(train.iloc[0], COLUMNS)
    # Each answer: 3 readable rows and 1 unreadable line.
    calls = fake_llm(monkeypatch, lambda p, chat, n: ["\n".join([line] * 3 + ["garbage"])])
    raw = synthetic.qwen_generate(train, cfg, 7, seed=42, variant="c", **SAMPLING)
    assert len(calls) == 3                               # 3 + 3 + 3 rows >= 7
    assert all(c["chat"] and c["n_sequences"] == 1 for c in calls)
    assert [c["seed"] for c in calls] == [42000, 42001, 42002]   # a new seed per call
    assert len(raw) == 7 and list(raw.columns) == COLUMNS
    assert raw.attrs == {"unparsed_lines": 3, "llm_calls": 3}


def test_qwen_generate_stops_after_three_times_the_needed_calls(cfg, train, monkeypatch):
    calls = fake_llm(monkeypatch, lambda p, chat, n: ["nothing useful"])
    raw = synthetic.qwen_generate(train, cfg, 10, seed=42, variant="c", **SAMPLING)
    assert len(calls) == 3 * 2                           # 10 rows / 5 per call = 2 calls
    assert raw.empty and raw.attrs["unparsed_lines"] == 6


def test_qwen_generate_b_samples_independent_answers(cfg, train, monkeypatch):
    line = synthetic.row_to_text(train.iloc[1], COLUMNS)
    calls = fake_llm(monkeypatch, lambda p, chat, n: [line] * n)
    monkeypatch.setattr(synthetic, "ensure_lora_adapter", lambda *args, **kwargs: "adapter")
    raw = synthetic.qwen_generate(train, cfg, 5, seed=42, variant="b", adapter_dir="x",
                                  lora={}, **SAMPLING)
    assert calls == [{"prompt": synthetic.LORA_PREFIX, "chat": False, "n_sequences": 5,
                      "seed": 42000}]
    assert len(raw) == 5


# --- LoRA adapter: reuse or train again ----------------------------------------------

def test_lora_adapter_is_reused_until_something_changes(cfg, tmp_outputs, tmp_path, train,
                                                        monkeypatch):
    write_splits(tmp_outputs, train)
    trained = []

    def fake_train_lora(train, val, data_cfg, model_name, lora, adapter_dir, allow_cpu, log):
        trained.append(dict(lora))
        adapter_dir.mkdir(parents=True, exist_ok=True)
        return pd.DataFrame({"epoch": [1], "train_loss": [1.0], "val_loss": [1.1]})

    monkeypatch.setattr(synthetic, "train_lora", fake_train_lora)
    adapter = tmp_path / "adapter"
    lora = {"r": 16, "epochs": 3, "seed": 42}

    def ensure(lora):
        return synthetic.ensure_lora_adapter(train, tmp_outputs, "Qwen/Qwen3-1.7B", lora, adapter)

    ensure(lora)
    assert len(trained) == 1
    assert (adapter / "metadata.json").exists()
    loss = pd.read_csv(tmp_path / "tables" / "cleveland" / "qwen_lora_loss.csv")
    assert loss["epoch"].tolist() == [1]

    ensure(lora)                                         # same settings: reused
    assert len(trained) == 1
    ensure({**lora, "r": 8})                             # other LoRA settings: trained again
    assert len(trained) == 2
    write_splits(tmp_outputs, fake_records(40, seed=5))  # other train.csv: trained again
    ensure({**lora, "r": 8})
    assert len(trained) == 3


def test_interrupted_training_is_not_reused(cfg, tmp_outputs, tmp_path, train, monkeypatch):
    write_splits(tmp_outputs, train)

    def failing_train_lora(*args):
        raise KeyboardInterrupt                          # e.g. stopped by the user

    monkeypatch.setattr(synthetic, "train_lora", failing_train_lora)
    with pytest.raises(KeyboardInterrupt):
        synthetic.ensure_lora_adapter(train, tmp_outputs, "m", {"r": 16}, tmp_path / "adapter")
    assert not (tmp_path / "adapter" / "metadata.json").exists()


# --- Pipeline ------------------------------------------------------------------------

def test_method_params_inherit_the_qwen_section():
    anon_cfg = {"qwen": {"model": "m", "n_samples": 212, "rows_per_call": 5},
                "qwen_a": {"n_example_rows": 10, "rows_per_call": 2}, "tabpfn": {"t": 1.0}}
    assert pipeline.method_params(anon_cfg, "qwen_a") == {
        "model": "m", "n_samples": 212, "rows_per_call": 2, "n_example_rows": 10}
    assert pipeline.method_params(anon_cfg, "qwen_c")["rows_per_call"] == 5
    assert pipeline.method_params(anon_cfg, "tabpfn") == {"t": 1.0}


LOG_HEADER = ("id,date,author,level,method,variant,min_group_size,seed,info_loss,reid_rate,"
              "dcr,exact_copies,metric_original,metric_anonymized,notes\n")


def qwen_anon_cfg(tmp_path, methods):
    return {
        "methods": methods,
        "min_group_size": [3],
        "seed": 42,
        "qwen": {"model": "fake", "n_samples": 12, "rows_per_call": 5},
        "qwen_a": {"n_example_rows": 10, "example_seed": 42},
        "qwen_b": {"adapter_dir": str(tmp_path / "adapter"), "lora": {"r": 16}},
        "tabpfn": {"n_samples": 5, "t": 1.0, "n_permutations": 1},
        "output_dir": str(tmp_path / "anonymized"),
        "experiments_log": str(tmp_path / "experiments.csv"),
    }


def test_pipeline_runs_the_three_qwen_variants(tmp_outputs, tmp_path, train, monkeypatch):
    write_splits(tmp_outputs, train)
    (tmp_path / "experiments.csv").write_text(LOG_HEADER, encoding="utf-8")

    def fake_qwen(variant):
        def generate(train, data_cfg, n_samples, seed, **params):
            if variant == "a":                           # copies the 10 example rows
                rows, _ = synthetic.select_example_rows(train, 10, params["example_seed"])
                rows = pd.concat([rows] * 2).head(n_samples)
            else:                                        # real rows with age + 3
                rows = train.sample(n_samples, random_state=seed, replace=True)
                rows = rows.assign(age=rows["age"] + 3)
            raw = rows[COLUMNS].reset_index(drop=True)
            raw.attrs = {"unparsed_lines": 1, "llm_calls": 2}
            return raw
        return generate

    for method, variant in pipeline.VARIANTS.items():
        monkeypatch.setitem(pipeline.SYNTHETIC_METHODS, method, fake_qwen(variant))
    anon_cfg = qwen_anon_cfg(tmp_path, ["qwen_c", "qwen_a", "qwen_b"])
    pipeline.run_anonymization(anon_cfg, data_cfg=tmp_outputs)

    for method in ("qwen_c", "qwen_a", "qwen_b"):
        out = pd.read_csv(tmp_path / "anonymized" / "cleveland" / f"{method}.csv")
        assert list(out.columns) == COLUMNS + ["num_bin"]          # no row_id
        assert len(out) == 12
        assert (out["num_bin"] == (out["num"] > 0).astype(int)).all()

    log = pd.read_csv(tmp_path / "experiments.csv", keep_default_na=False)
    assert log["method"].tolist() == ["qwen_c", "qwen_a", "qwen_b"]
    assert log["variant"].tolist() == ["c", "a", "b"]
    assert (log["level"] == "high").all()
    assert (log["seed"] == 42).all()
    assert "example_copies=12" in log.loc[1, "notes"]
    assert "unparsed_lines=1" in log.loc[0, "notes"]

    summary = pd.read_csv(tmp_path / "tables" / "cleveland" / "synthetic_summary.csv")
    assert summary["variant"].tolist() == ["c", "a", "b"]
    a = summary.set_index("method").loc["qwen_a"]
    assert a["example_copies"] == 12 and a["exact_copies"] == 12
    assert a["duplicated_rows"] == 2                     # 12 rows from 10 examples


def test_qwen_is_not_run_unless_listed(tmp_outputs, tmp_path, train, monkeypatch):
    write_splits(tmp_outputs, train)
    (tmp_path / "experiments.csv").write_text(LOG_HEADER, encoding="utf-8")

    def must_not_run(*args, **kwargs):
        raise AssertionError("Qwen was run but it is not in methods")

    def fake_tabpfn(train, data_cfg, n_samples, seed, **params):
        return train[COLUMNS].head(n_samples).assign(age=lambda d: d["age"] + 3)

    for method in pipeline.VARIANTS:
        monkeypatch.setitem(pipeline.SYNTHETIC_METHODS, method, must_not_run)
    monkeypatch.setitem(pipeline.SYNTHETIC_METHODS, "tabpfn", fake_tabpfn)
    pipeline.run_anonymization(qwen_anon_cfg(tmp_path, ["tabpfn"]), data_cfg=tmp_outputs)
    assert pd.read_csv(tmp_path / "experiments.csv")["method"].tolist() == ["tabpfn"]


# --- Optional: real Qwen3 ------------------------------------------------------------

@pytest.mark.skipif(
    os.environ.get("RUN_SLOW_TESTS") != "1" or not _gpu_available(),
    reason="slow: set RUN_SLOW_TESTS=1 (needs a GPU; downloads Qwen3-1.7B the first time)",
)
def test_real_qwen_c_writes_readable_rows(cfg):
    from anonml.anonymization.pipeline import load_train

    raw = synthetic.qwen_generate(
        load_train(cfg), cfg, 5, seed=42, variant="c", model="Qwen/Qwen3-1.7B",
        rows_per_call=5, temperature=0.7, top_p=0.8, top_k=20, max_new_tokens=500)
    print(raw.attrs)
    print(raw)
    assert list(raw.columns) == COLUMNS
    assert raw.attrs["llm_calls"] >= 1
    synthetic.free_qwen()
