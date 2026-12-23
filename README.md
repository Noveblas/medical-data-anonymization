# Clustering-Based Anonymization of Hospital Records: Privacy Attacks and Utility Evaluation

> Anonymizing medical records with clustering (microaggregation), then attacking the result and measuring what utility survives.

**Course:** Aprendizaje Automático · Grado en Física (4th year) · Universidad Europea de Valencia
**Academic year:** 2026–27 · **Status:** final version

## About

Hospitals can help research by releasing medical records, but removing names is not enough: a combination of ordinary attributes (age, sex, blood pressure...) can single out a patient. In this project we anonymize two public medical datasets with clustering-based microaggregation (our own K-means, with MDAV as a non-ML baseline) and compare it with synthetic data from pretrained models. We then attack every released file and train classifiers on it, because anonymizing alone proves nothing. The main question is how much predictive utility is lost when records are anonymized at a level that resists re-identification attacks.

## Pipeline

1. **EDA** — validate the raw file, clean and split the data, and fill missing values with train statistics. Use the full cleaned data for global quality checks and descriptive privacy metrics before anonymization; use only train for correlations and comparisons by diagnosis. Both views use data before imputation. Command: `anonml-eda`.
2. **Anonymization** — clustering-based microaggregation (our own K-means as main method and MDAV as non-ML baseline, k = 3, 5 and 10) and synthetic data from a pretrained tabular model (TabPFN) and a pretrained language model (Qwen3-1.7B).
3. **Attack** — attack every released dataset (and the original as reference): record linkage on the microaggregated files, exact copies / DCR / membership inference on the synthetic ones, and attribute inference of the diagnosis (`num_bin` in Cleveland, `cardio` in Ulianova) on all of them. Command: `anonml-attack`.
4. **Utility** — measure information loss (SSE / SST on the scaled quasi-identifiers) and the change in test ROC-AUC of the prediction models when they are trained on each released file instead of the original train split.
5. **Prediction** — predict the diagnosis (`num_bin` in Cleveland, `cardio` in Ulianova) with logistic regression and a random forest, plus a majority-class dummy as the floor. All of them are evaluated on the same original test split.

## Repository structure

- `src/anonml/` — Python package with the code of every stage:
  - `cli.py` — terminal commands (`anonml-eda`, `anonml-anonymize`, ...), registered in `pyproject.toml`.
  - `config.py` — loads and checks the YAML configs; paths are relative to the repository root.
  - `data/` — loading and validation (`loader.py`), cleaning and imputation (`preprocessing.py`), train/val/test split (`splits.py`).
  - `eda/` — descriptive tables (`profiling.py`), pre-anonymization privacy metrics (`privacy.py`), figures (`plots.py`) and the phase-1 pipeline (`pipeline.py`).
  - `anonymization/` — K-means microaggregation written by us (`kmeans_microagg.py`), MDAV (`mdav.py`), shared steps such as scaling and merging small groups (`base.py`), information loss (`info_loss.py`), TabPFN and Qwen3 generators (`synthetic.py`), error analysis (`analysis.py`), figures (`plots.py`) and the phase-2 pipeline (`pipeline.py`).
  - `attacks/` — linkage attack (`linkage.py`), group reconstruction (`risk_metrics.py`), DCR and membership inference on synthetic data (`membership.py`), attribute inference (`attribute_inference.py`), the phase-3 pipeline (`pipeline.py`) and the figures of the attack notebook (`plots.py`).
  - `prediction/` — models (`models.py`), training on the original data (`train.py`) and metrics (`evaluate.py`).
  - `utility/` — comparison of the models trained on every release and the privacy-utility plot (`downstream.py`), and bootstrap intervals of the ROC-AUC change (`bootstrap.py`).
  - `report_figures.py` — figures and LaTeX tables of the report.
  - `utils/` — seed, logging and save helpers.
- `configs/` — YAML files with all parameters. Everything specific to a dataset is in its `data.yaml`: `configs/` holds the Cleveland settings and `configs/ulianova/` the Ulianova ones.
- `data/` — data files are not versioned; see [`data/README.md`](data/README.md) to obtain and place the dataset.
- `scripts/` — `run_ulianova_utility.py` runs the prediction and utility stages from the terminal (for either dataset).
- `results/` — `experiments.csv` (committed); `figures/` and `tables/` are generated locally and not committed.
- `test/` — `pytest` tests (loading, cleaning, no leakage, EDA, anonymization, attacks, prediction, utility).
- `docs/` — problem statement ([`problem.md`](docs/problem.md)), decisions log ([`decisions.md`](docs/decisions.md)) and notes of the Ulianova run ([`ulianova_notes.md`](docs/ulianova_notes.md)).
- `notebooks/` — `01_eda.ipynb` shows the EDA results, `02_baselines.ipynb` the prediction models, the utility comparison and the privacy-utility plot, `03_anonymization.ipynb` the anonymized and synthetic data and `04_attacks.ipynb` the privacy attacks with their figures (they only call the package; `04_attacks.ipynb` runs the attack pipeline without writing to `results/experiments.csv`). They use Cleveland by default; to see Ulianova, set `CONFIG_DIR = "configs/ulianova"` in the first code cell. The written comments describe Cleveland unless they say otherwise.
- `report/` — report (memoria) sources.

## Getting started

- **Requirements:** conda (Anaconda or Miniconda), Python 3.11 (installed by the environment). No GPU needed for the EDA or for K-means and MDAV. The synthetic generators need an NVIDIA GPU; TabPFN also needs a TabPFN licence token (see below).
- **Install** (same commands on Mac Terminal and Windows PowerShell / Anaconda Prompt), from the repository root:
  ```
  conda env create -f environment.yml
  conda activate anonml
  nbstripout --install
  ```
  `nbstripout --install` is run once per clone; it removes notebook outputs before each commit.
  If the environment already exists, update it with `conda env update -f environment.yml --prune`.
- **Data:** download the Cleveland file and place it at `data/raw/processed.cleveland.data` (see [`data/README.md`](data/README.md)).
- **Run phase 1 (EDA):** `anonml-eda` (uses `configs/data.yaml`; another config: `anonml-eda --config path/to/file.yaml`).
- **Run the tests:** `pytest`
- **Optional, who ran it:** the commands that write to `results/experiments.csv` (all except `anonml-eda`) accept `--author`, for example `--author Marco`. Without it, `team` is written.
- **Notebook:** open `notebooks/01_eda.ipynb` in VS Code or Jupyter with the `anonml` kernel and run all cells.
- **Run phase 2 (anonymization):** `anonml-anonymize` (after `anonml-eda`; uses `configs/anonymization.yaml`). Methods: K-means microaggregation and the MDAV baseline, each for every k in `min_group_size`, and synthetic data from TabPFN and Qwen3 (`qwen_c`, `qwen_a`, `qwen_b`), run once each (k does not apply). Each run appends one row to `results/experiments.csv`. Without `--methods` all of them are run (about 30 minutes, GPU needed).
  - Only some methods: `anonml-anonymize --methods tabpfn` (or `--methods kmeans mdav`). The YAML is not changed; only the rows of those methods are replaced in the summary tables.
  - **TabPFN** needs a CUDA GPU and the environment variable `TABPFN_TOKEN` with your TabPFN licence key (accept the licence once on the TabPFN website; the weights are downloaded on the first run). It runs locally: the data is not sent anywhere. With 212 rows and `n_permutations` = 3 it took about 20 s on an RTX 5070 once the weights were downloaded. Settings: section `tabpfn:` of `configs/anonymization.yaml`.
  - Optional test with the real TabPFN (10 rows): `RUN_SLOW_TESTS=1` (PowerShell: `$env:RUN_SLOW_TESTS="1"`), then `pytest test/test_synthetic.py -k real_tabpfn`. By default it is skipped.
  - **Qwen3-1.7B**, one command per variant (no token needed):
    - `anonml-anonymize --methods qwen_c` — column descriptions only, no real row in the prompt.
    - `anonml-anonymize --methods qwen_a` — descriptions plus 10 real train rows. **Its output contains copies of real records** (95 of 212 rows in our run): treat `qwen_a.csv` as real patient data.
    - `anonml-anonymize --methods qwen_b` — LoRA fine-tuning on train (needs `val.csv` too), then generation. The adapter is saved in `models/qwen3_lora/` and reused while the model, the LoRA settings and `train.csv` do not change.
  - Measured on an RTX 5070 (12 GB): about 10 min per variant; LoRA training (3 epochs) under 1 min. GPU memory in the feasibility test: 3.6 GB generating, 5.2 GB training. Settings: sections `qwen`, `qwen_a`, `qwen_b` of `configs/anonymization.yaml` and the column descriptions in `configs/data.yaml` (`llm`).
  - The model is downloaded the first time (about 200 s) to the Hugging Face cache of your user (`~/.cache/huggingface`), not to the repository.
  - Synthetic files are not committed. `qwen_b.csv` needs the trained adapter and a GPU: whoever generates it shares it with the team by another channel.
  - Optional test with the real Qwen3: with `RUN_SLOW_TESTS=1`, `pytest test/test_synthetic_qwen.py -k real_qwen`.
- **Run phase 3 (attacks):** `anonml-attack` (uses `configs/attack.yaml`; no GPU, a few seconds). It needs `data/processed/cleveland/train.csv` and `test.csv` and the released files in `data/anonymized/cleveland/` (from `anonml-anonymize`, or shared by the team). A missing release (e.g. `qwen_b.csv`) is skipped with a warning. Each release attacked appends one row to `results/experiments.csv` (`reid_rate`, `dcr`, `exact_copies`; the other metrics in `notes`).
  - Attacker model: knows the 5 real quasi-identifiers of a person (worst case). The test split is the control group of people who are not in the release.
- **Run phases 4 and 5 (utility and prediction), Cleveland:** needs the processed splits and the 10 released files. No GPU. It appends its rows to `results/experiments.csv` (add `--no-log` to avoid it):
  ```
  python scripts/run_ulianova_utility.py --data configs/data.yaml --prediction configs/prediction.yaml
  ```
  `notebooks/02_baselines.ipynb` shows the same results with comments. Its privacy-utility plot also needs the output of `anonml-attack`.
- **Commands not implemented:** `anonml-utility` and `anonml-predict` (use the script above). `anonml-all` runs the EDA, the anonymization and the attacks and then stops with an error at the utility stage.
- **Second dataset (Ulianova, cardiovascular disease):** place `data/raw/cardio_train.csv` (see [`data/README.md`](data/README.md)) and run the same commands with the configs in `configs/ulianova/` (outputs go to `ulianova/` sub-folders, so nothing of Cleveland is overwritten). Same methods as Cleveland: K-means, MDAV, TabPFN and the three Qwen variants:
  ```
  anonml-eda --config configs/ulianova/data.yaml
  anonml-anonymize --config configs/ulianova/anonymization.yaml --methods kmeans mdav
  anonml-anonymize --config configs/ulianova/anonymization.yaml --methods tabpfn
  anonml-anonymize --config configs/ulianova/anonymization.yaml --methods qwen_a
  anonml-anonymize --config configs/ulianova/anonymization.yaml --methods qwen_b
  anonml-anonymize --config configs/ulianova/anonymization.yaml --methods qwen_c
  anonml-attack --config configs/ulianova/attack.yaml
  python scripts/run_ulianova_utility.py
  ```
  The synthetic generators are the same as for Cleveland (GPU and `TABPFN_TOKEN` needed). Every method uses the same 4,000 train rows and releases 4,000 rows (the size of train, as for Cleveland). The generators work in batches of 500 rows (`batch_size` in `configs/ulianova/anonymization.yaml`), 8 batches each. Every batch is saved in `data/anonymized/ulianova/batches/` and reused by a later run with the same settings, so a stopped run continues where it stopped. The LoRA adapter of Ulianova is saved in `models/qwen3_lora_ulianova/` (Cleveland's stays in `models/qwen3_lora/`). Notes, timings and results: [`docs/ulianova_notes.md`](docs/ulianova_notes.md).
- **Figures and tables of the report:** after running every stage for both datasets, `python -m anonml.report_figures` writes them again in `report/figures/` and `report/tables/`.
- **Outputs:** the paths below are those of Cleveland; Ulianova uses the same names in `ulianova/` sub-folders.
- **Outputs of `anonml-eda`** (not committed, regenerate them with the command):
  - `data/processed/cleveland/` — `train.csv`, `val.csv`, `test.csv` (imputed) and `imputation.json`.
  - `results/tables/cleveland/` — profile, outliers, correlations, split summary, privacy metrics (CSV) and the validation report.
  - `results/figures/cleveland/` — distributions, box plots, categorical counts, correlations, privacy metrics (PNG).
- **Outputs of `anonml-anonymize`** (not committed):
  - `data/anonymized/cleveland/<method>_k<k>.csv` (`kmeans`, `mdav`) — anonymized train split (same rows, `row_id` and columns; only the quasi-identifiers change).
  - `results/tables/cleveland/anonymization_summary.csv` — one row per run: information loss, observed k, group sizes, changed `sex`/`fbs`, homogeneity of `num`.
  - `results/tables/cleveland/anonymization/<method>_k<k>_groups.csv` — group of every record.
  - `data/anonymized/cleveland/tabpfn.csv` — 212 synthetic records: the 14 original columns plus `num_bin` (recomputed from `num`), no `row_id` (they are not real patients).
  - `data/anonymized/cleveland/qwen_c.csv`, `qwen_a.csv`, `qwen_b.csv` — same format as `tabpfn.csv`.
  - `results/tables/cleveland/qwen_lora_loss.csv` — train and val loss per LoRA epoch.
  - `results/tables/cleveland/synthetic_summary.csv` — one row per synthetic method: rows generated and discarded, attempts, time, exact copies and DCR (with the train-train reference).

- **Outputs of `anonml-attack`** (not committed), in `results/tables/cleveland/attacks/`:
  - `attack_summary.csv` — one row per release with every attack metric.
  - `linkage_<release>.csv` — one row per train person: candidates, whether the own record was found, probability of re-identification (error analysis).
  - `membership_<release>.csv` — synthetic releases: DCR and membership-inference AUC of every repetition.

- **Outputs of the utility stage** (not committed):
  - `results/tables/cleveland/prediction/` — metrics, feature importance and coefficients of the models trained on the original data.
  - `results/tables/cleveland/utility/` — `training_audit.csv` (size, class balance and copies of every training file), `val_comparison.csv` and `test_comparison.csv` (metrics, change against the original and 95 % bootstrap interval).
  - `results/figures/cleveland/prediction/` and `results/figures/cleveland/utility/` — figures.

## Team and contributions

| Member | GitHub | Main contributions |
| --- | --- | --- |
| Marco Novellini Blasco | Noveblas | Synthetic data with the pretrained models (TabPFN and Qwen3), anonymization notebook (03) |
| Ignacio Ibáñez Micó | nacho-ibanezmico | Data loading, cleaning and split, EDA and notebook 01, prediction models, utility evaluation with bootstrap intervals and notebook 02 |
| Marcos Aldana Llavero | Quetes-19 | Privacy attacks and attack notebook (04) |

**Done by the three of us:** repository structure and configuration, K-means microaggregation and MDAV, adaptation of the code to the Ulianova dataset, privacy-utility plot and figures of the report, the report and the poster.

## Use of generative AI

We used generative AI tools to get advice on which datasets to use, to guide us in the design of the microaggregation model, to implement the pretrained models (TabPFN and Qwen3) and, through AI agents, to run the code.

## Results

Every release is compared with the original train split on the same original test (46 patients in Cleveland, 1,500 in Ulianova):

- **Identity:** the linkage attack re-identifies 100 % (Cleveland) and 92.8 % (Ulianova) of the people in the original data. With k = 10 it falls to 5.9 % and 5.7 % with K-means, and to 7.6 % and 8.0 % with MDAV.
- **Utility of microaggregation:** no measurable loss for k ≤ 10. The ROC-AUC changes by less than 0.01 in Cleveland and less than 0.001 in Ulianova, and every 95 % interval includes 0.
- **Diagnosis:** it is less protected than identity. With k = 3, up to 34 % of the people are in a group where everyone has the same diagnosis.
- **Synthetic data:** TabPFN keeps most of the utility in both datasets (ROC-AUC loss of at most 0.027) without exact copies. The Qwen3 variants lose more in most cases, and in Cleveland the variant with example rows released 95 exact copies of real patients.

Full discussion in the report ([`report/main.tex`](report/main.tex)); details of the second dataset in [`docs/ulianova_notes.md`](docs/ulianova_notes.md).

## Licence and data

Code under the MIT licence (see [`License`](License)). The datasets have their own terms: [Heart Disease (UCI)](https://archive.ics.uci.edu/dataset/45/heart+disease) is under CC BY 4.0; for [Cardiovascular Disease (Ulianova)](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset), the Kaggle page lists the licence as "Unknown", so we do not redistribute the data. No patient data is stored in this repository.
