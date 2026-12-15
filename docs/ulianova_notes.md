# Ulianova notes (N = 4,000 for every method)

Second dataset: Cardiovascular Disease (Ulianova, Kaggle), `data/raw/cardio_train.csv`.
Same exercise as Cleveland, with every method on the same 4,000 train rows and every
release of 4,000 rows, so differences come from the method and not from the size.

> **Status:** code, configs and tests are written; the pipeline has **not been run yet**.
> Every `TODO` below is filled in by whoever runs it (GPU machine).

Settings: `configs/ulianova/*.yaml`. Decisions and reasons: [`decisions.md`](decisions.md).

## How to reproduce

From the repository root, with the `anonml` conda env active:

```bash
# 0. Tests (Cleveland and Ulianova code)
pytest -q

# 1. EDA, cleaning, 7,000-row subset and split 4,000 / 1,500 / 1,500
anonml-eda --config configs/ulianova/data.yaml
#    check results/tables/ulianova/cleaning_steps.csv (7,000 rows at the end)
#    and results/tables/ulianova/split_summary.csv (4,000 / 1,500 / 1,500 and cardio share)

# 2. Microaggregation (CPU): kmeans and mdav, k = 3, 5, 10
anonml-anonymize --config configs/ulianova/anonymization.yaml --methods kmeans mdav --author <name>

# 3. Generators (GPU), one at a time and in this order
anonml-anonymize --config configs/ulianova/anonymization.yaml --methods tabpfn --author <name>
anonml-anonymize --config configs/ulianova/anonymization.yaml --methods qwen_b --author <name>
anonml-anonymize --config configs/ulianova/anonymization.yaml --methods qwen_a --author <name>
anonml-anonymize --config configs/ulianova/anonymization.yaml --methods qwen_c --author <name>

# 4. Attacks on the original train + the 10 releases
anonml-attack --config configs/ulianova/attack.yaml --author <name>

# 5. Utility: dummy, logistic and random forest trained on every release,
#    evaluated on the same real test (1,500 rows), with bootstrap interval
python scripts/run_ulianova_utility.py --author <name>
```

Batches of 500 rows are saved in `data/anonymized/ulianova/batches/`: if a generator run
stops, run the same command again and it continues from the last saved batch.

Notebooks 01-04: set `CONFIG_DIR = "configs/ulianova"` in the first code cell to run them
on Ulianova. Leave it as `"configs"` when committing.

### Checks after each step

- EDA: 7,000 rows after cleaning and subset; 4,000 / 1,500 / 1,500 in the split.
- Microaggregation (6 files): 4,000 rows; every QI combination appears at least k times;
  non-QI columns identical to train; `row_id` kept.
- Generators (4 files): 4,000 valid rows; no `id` column; codes inside `allowed_values`.
- Common size: `train.csv` and the 10 released files have exactly 4,000 rows.

## Hardware and run times

GPU used: TODO

Reference times measured on an RTX 5070 (for planning):

| Order | Method | Reference time | First batch (real) | Total (real) |
| --- | --- | ---: | ---: | ---: |
| 1 | `tabpfn` (8 batches) | ~2 min per batch, ~15 min | TODO | TODO |
| 2 | `qwen_b` (LoRA 3 epochs + 8 batches) | LoRA ~10 min + ~5 min per batch, ~50 min | TODO | TODO |
| 3 | `qwen_a` (8 batches) | ~18 min per batch, ~2.4 h | TODO | TODO |
| 4 | `qwen_c` (8 batches) | ~18 min per batch, ~2.4 h | TODO | TODO |

## Results: microaggregation

Tables: `results/tables/ulianova/`. ROC-AUC on the real test (1,500 rows); delta = release − original.

| Release | IL % | Groups | Linkage re-identification | Attr. inference train | Attr. inference test | Gap | ROC-AUC logistic (Δ) | ROC-AUC forest (Δ) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| original | – | – | TODO | TODO | TODO | TODO | TODO | TODO |
| kmeans_k3 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| kmeans_k5 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| kmeans_k10 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| mdav_k3 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| mdav_k5 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| mdav_k10 | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |

## Results: generators

Exact copies and duplicates as count and % of 4,000. DCR reference: train vs train.
Membership inference AUC: mean ± std over 5 repetitions.

| Release | Rows | Exact copies (n, %) | Duplicate rows (n, %) | DCR mean / median | DCR train vs test | MIA AUC | Attr. inference (train / test / gap) | ROC-AUC (Δ, 95 % bootstrap CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train (reference) | 4,000 | – | TODO | TODO | – | – | TODO | TODO |
| tabpfn | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| qwen_c | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| qwen_a | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |
| qwen_b | TODO | TODO | TODO | TODO | TODO | TODO | TODO | TODO |

## Problems found

TODO (fill in while running: errors, out-of-memory, rows rejected by validation, ...).

## Questions for Marco

- TODO

## Decisions taken by Claude Code

- **Previous outputs backed up before overwriting.** This computer already had Ulianova
  outputs from the earlier run on `feat/ulianova` (other settings: 7,000 train rows, LoRA of
  1 epoch). They are not versioned, so they were copied to
  `data/external/ulianova_previous_run/` (ignored by git). Reason: they could not be
  recovered after being overwritten. None of them is reused: `train.csv` changed, so their
  batches and LoRA adapter do not match and are generated again.
- **Commits made by Claude Code.** The run prompt asks for them, which replaces the earlier
  preference of only proposing commit messages for this run.
- **Environment activated by setting `PATH`** (the shell had no `conda` command). A first
  `pytest` run with `Library\bin` missing crashed inside `numpy.linalg.svd` (Windows DLL
  error `0xc06d007f`); with the full `conda activate` entries it passed. No code changed.
- **A commit after each step, even when the step only produces ignored files** (data and
  tables are not versioned): the commit records the step in these notes.

## Run log

- Tests before the run: 231 passed, 2 skipped (the slow tests of the real TabPFN and Qwen3).
- EDA: 70,000 raw rows, 68,586 after cleaning, 7,000 sampled; split 4,000 / 1,500 / 1,500
  with a `cardio` share of 0.495 in the three parts.
- Microaggregation: 6 files checked (4,000 rows, every QI combination at least k times,
  non-QI columns identical to train, `row_id` kept).
- `tabpfn`: 4,000 valid rows (0 discarded), no `id` column, codes inside `allowed_values`.
  First batch 65 s, total 479 s (8.0 min).
- `qwen_b`: LoRA retrained (3 epochs, 621 s), 4,000 valid rows (0 discarded), no `id` column,
  codes inside `allowed_values`. First batch about 5.3 min of generation (15.8 min including
  the LoRA training), total 3162 s (52.7 min).
- `qwen_a`: 4,000 valid rows (0 discarded), no `id` column, codes inside `allowed_values`.
  First batch (alone) 18.5 min, second batch (with `qwen_c` in parallel) 23.0 min (+24 %,
  below the 60 % limit, so both were kept running). Total 10816 s (3.0 h).
- `qwen_c`: 4,000 valid rows (0 discarded), no `id` column, codes inside `allowed_values`.
  Started right after the first batch of `qwen_a`; first batch 25.5 min in parallel, last batch
  (alone) 18.0 min. Total 11433 s (3.2 h).
