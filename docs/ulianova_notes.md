# Ulianova notes (N = 4,000 for every method)

Second dataset: Cardiovascular Disease (Ulianova, Kaggle), `data/raw/cardio_train.csv`.
Same exercise as Cleveland, with every method on the same 4,000 train rows and every
release of 4,000 rows, so differences come from the method and not from the size.

> **Status:** the whole pipeline was run on 2026-12-14 / 15 on an RTX 5070 (EDA,
> 6 microaggregated releases, 4 synthetic releases, attacks and utility). Results below.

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
anonml-anonymize --config configs/ulianova/anonymization.yaml --methods kmeans mdav

# 3. Generators (GPU), one at a time and in this order
anonml-anonymize --config configs/ulianova/anonymization.yaml --methods tabpfn
anonml-anonymize --config configs/ulianova/anonymization.yaml --methods qwen_b
anonml-anonymize --config configs/ulianova/anonymization.yaml --methods qwen_a
anonml-anonymize --config configs/ulianova/anonymization.yaml --methods qwen_c

# 4. Attacks on the original train + the 10 releases
anonml-attack --config configs/ulianova/attack.yaml

# 5. Utility: dummy, logistic and random forest trained on every release,
#    evaluated on the same real test (1,500 rows), with bootstrap interval
python scripts/run_ulianova_utility.py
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

GPU used: NVIDIA GeForce RTX 5070 (11.9 GB visible to PyTorch 2.11.0, CUDA 12.8).

Reference times are the ones measured on an RTX 5070 before the run (for planning):

| Order | Method | Reference time | First batch (real) | Total (real) |
| --- | --- | ---: | ---: | ---: |
| 1 | `tabpfn` (8 batches) | ~2 min per batch, ~15 min | 65 s | 8.0 min |
| 2 | `qwen_b` (LoRA 3 epochs + 8 batches) | LoRA ~10 min + ~5 min per batch, ~50 min | 15.8 min (LoRA 10.5 min + 5.3 min) | 52.7 min |
| 3 | `qwen_a` (8 batches) | ~18 min per batch, ~2.4 h | 18.5 min (alone) | 3.0 h |
| 4 | `qwen_c` (8 batches) | ~18 min per batch, ~2.4 h | 25.5 min (in parallel) | 3.2 h |

K-means and MDAV run on the CPU; their run times were not recorded.

**Qwen (a) and (c) in parallel: yes.** `qwen_c` was started when the first batch of `qwen_a`
ended. The next `qwen_a` batch took 23.0 min instead of 18.5 min (+24 %, below the 60 % limit),
with about 9.3 GB of GPU memory in use. Both variants finished 3 h 29 min after `qwen_a`
started. One after the other they would have taken about 4 h 52 min (estimate: 8 x 18.5 min +
8 x 18.0 min, from the batches that ran alone), so the gain was about 1 h 20 min.

## Results: microaggregation

Tables: `results/tables/ulianova/`. ROC-AUC on the real test (1,500 rows); delta = release − original.

| Release | IL % | Groups | Linkage re-identification | Attr. inference train | Attr. inference test | Gap | ROC-AUC logistic (Δ) | ROC-AUC forest (Δ) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| original | – | – | 0.928 | 0.724 | 0.578 | +0.146 | 0.805 (0.000) | 0.808 (0.000) |
| kmeans_k3 | 1.24 | 840 | 0.206 | 0.703 | 0.602 | +0.101 | 0.805 (0.000) | 0.808 (0.000) |
| kmeans_k5 | 2.20 | 486 | 0.116 | 0.666 | 0.581 | +0.085 | 0.805 (0.000) | 0.807 (−0.001) |
| kmeans_k10 | 3.97 | 244 | 0.057 | 0.613 | 0.608 | +0.005 | 0.805 (0.000) | 0.807 (0.000) |
| mdav_k3 | 0.93 | 1333 | 0.289 | 0.712 | 0.578 | +0.134 | 0.805 (0.000) | 0.808 (+0.001) |
| mdav_k5 | 1.77 | 800 | 0.164 | 0.690 | 0.588 | +0.102 | 0.805 (0.000) | 0.808 (0.000) |
| mdav_k10 | 3.30 | 400 | 0.080 | 0.630 | 0.575 | +0.056 | 0.805 (0.000) | 0.808 (+0.001) |

People in groups where everyone has the same `cardio` value (`pct_people_homogeneous` in
`results/experiments.csv`): K-means 14.0 / 3.6 / 0.2 % and MDAV 32.5 / 12.4 / 2.0 %
for k = 3 / 5 / 10.

**Reading**

- **Identity:** re-identification falls as k grows and is always below 1/k. For the same k,
  K-means is lower than MDAV because merging the small groups leaves fewer and larger groups;
  the price is a slightly higher information loss.
- **Diagnosis:** with k = 3 it is still exposed for many people (homogeneous groups above).
  With k = 10 this almost disappears.
- **Utility:** no measurable loss. Every ROC-AUC change is below 0.001 and every 95 % interval
  includes 0. This does not prove that the releases are equivalent: there is one split and one
  training per release, and only k ≤ 10 was tested.
- **Possible reason (not checked):** only the 4 QIs change, and the most important predictor,
  `ap_hi`, is released unchanged.

**Compared with Cleveland** (212 train rows, 5 QIs, test of 46)

| | Cleveland | Ulianova |
| --- | ---: | ---: |
| IL %, k = 3 to 10, K-means | 9.4 to 24.4 | 1.2 to 4.0 |
| IL %, k = 3 to 10, MDAV | 8.0 to 28.2 | 0.9 to 3.3 |
| Re-identification, original data | 100 % | 92.8 % |
| Re-identification, k = 10, K-means / MDAV | 5.9 / 7.6 % | 5.7 / 8.0 % |
| People in homogeneous groups, k = 3, K-means / MDAV | 22.6 / 34.0 % | 14.0 / 32.5 % |
| Largest ROC-AUC change, absolute value | 0.008 | 0.001 |

Protection is similar, but information loss is much lower in Ulianova: with 4,000 records every
person has close neighbours, and with 212 they do not. The number of QIs also differs (5 and 4),
so the size is not the only possible cause.

Figures: the privacy-utility plot is in `notebooks/02_baselines.ipynb`, and the figures and tables
of the report (both datasets) in `report/figures/` and `report/tables/`, written by
`python -m anonml.report_figures` (added on 2026-12-22).

## Results: generators

Exact copies and duplicates as count and % of 4,000. DCR reference: train vs train.
Membership inference AUC: mean ± std over 5 repetitions.

| Release | Rows | Exact copies (n, %) | Duplicate rows (n, %) | DCR mean / median | DCR train vs test | MIA AUC | Attr. inference (train / test / gap) | ROC-AUC (Δ, 95 % bootstrap CI) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| train (reference) | 4,000 | – | 19, 0.5 % | 0.834 / 0.681 | – | – | 0.724 / 0.578 / +0.146 | LR 0.805; RF 0.808 |
| tabpfn | 4,000 | 0, 0.0 % | 0, 0.0 % | 1.264 / 1.023 | 1.471 vs 1.485 | 0.513 ± 0.002 | 0.570 / 0.571 / −0.001 | LR 0.800 (−0.005 [−0.008, −0.001]); RF 0.805 (−0.003 [−0.008, +0.003]) |
| qwen_c | 4,000 | 0, 0.0 % | 3,798, 95.0 % | 1.963 / 1.920 | 2.113 vs 2.112 | 0.510 ± 0.005 | 0.513 / 0.511 / +0.002 | LR 0.556 (−0.249 [−0.279, −0.217]); RF 0.433 (−0.374 [−0.412, −0.336]) |
| qwen_a | 4,000 | 0, 0.0 % | 3,724, 93.1 % | 1.113 / 0.763 | 1.250 vs 1.245 | 0.513 ± 0.002 | 0.526 / 0.536 / −0.010 | LR 0.768 (−0.037 [−0.051, −0.023]); RF 0.710 (−0.097 [−0.119, −0.076]) |
| qwen_b | 4,000 | 112, 2.8 % | 529, 13.2 % | 0.283 / 0.252 | 0.387 vs 0.399 | 0.510 ± 0.001 | 0.587 / 0.586 / +0.001 | LR 0.800 (−0.005 [−0.010, +0.001]); RF 0.788 (−0.019 [−0.027, −0.012]) |

## Problems found

- **No errors, no out-of-memory and no rejected rows** in the pipeline: every generator
  produced 4,000 valid rows from 4,000 generated, and every file passed the checks.
- **Tests crashed once because of the shell setup**, not the code (see the execution notes below).
- **Qwen3 (c) and (a) have very little variety.** Only 202 (c) and 276 (a) distinct rows out of
  4,000, and `cardio` = 1 in 11.7 % (c) and 6.3 % (a) against 49.5 % in train. The settings were
  not changed (the prompt and the sampling are part of the method). It explains their low
  utility, so it belongs in the error analysis.
- **Qwen3 (b) matches real records by chance, not by memorization:** 112 of its 4,000 rows
  (2.8 %) equal a train row (86 train people), but it matches unseen people at the same rate.
  With reference sets of the same size (1,500 rows), the matches are: random train subsample
  45.5 on average (31-56 over 20 draws), test 45, validation 55, and 42.4 (28-56) for clean
  rows never used in the experiment. The membership inference AUC is 0.510. The matches come
  from very common profiles (`smoke`, `alco` and `active` are constant in `qwen_b`, `ap_hi`
  takes only 5 values), not from copied patients. Still, 86 real train records appear
  unchanged in the file, so it should not be shared as if it held no real profile.
  Other figures: 529 duplicated rows, `cardio` = 1 in 28.7 %.
- **LoRA validation loss is lowest after the first epoch** (0.494, then 0.515 and 0.519). The
  3 fixed epochs were kept, as configured (`results/tables/ulianova/qwen_lora_loss.csv`).

## Execution notes

- **The run was launched with an AI agent (Claude Code)** following our configuration;
  nothing in `configs/ulianova/` was changed during the run.
- **Previous outputs were backed up.** An earlier run with other settings (7,000 train rows,
  LoRA of 1 epoch) was copied to `data/external/ulianova_previous_run/` (ignored by git). None
  of it was reused: `train.csv` changed, so batches and LoRA adapter were generated again.
- **Windows environment:** a first `pytest` run without `Library\bin` in `PATH` crashed inside
  `numpy.linalg.svd` (DLL error `0xc06d007f`); with the conda environment fully activated it
  passed. No code changed.
- **Notebook check:** temporary copies of 01-04 were executed with
  `CONFIG_DIR = "configs/ulianova"`; `train.csv` and `experiments.csv` did not change.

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
- Attacks: original train and the 10 releases. Utility: 33 rows added to `experiments.csv`.
- Final checks: `train.csv` and the 10 released files have exactly 4,000 rows; notebooks 01-04
  run without errors on Ulianova.
- Tests after the run: 231 passed, 2 skipped (same as before).
