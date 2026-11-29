# Clustering-Based Anonymization of Hospital Records: Privacy Attacks and Utility Evaluation

> Anonymizing medical records with clustering (microaggregation), then attacking the result and measuring what utility survives.

**Course:** Aprendizaje Automático · Grado en Física (4th year) · <<FILL: university>>
**Academic year:** 2026–27 · **Status:** work in progress (preliminary README)

## About

<<FILL: 3–4 sentences. What problem the project addresses (releasing medical data without exposing patients), what you do (anonymize with clustering, attack, measure utility), and what the main question is.>>

## Pipeline

1. **EDA** — explore and clean the dataset.
2. **Anonymization** — clustering-based microaggregation (K-means as base method, plus <<FILL: variants you keep>>).
3. **Attack** — estimate re-identification / attribute-inference risk on the anonymized data.
4. **Utility** — measure information loss and the effect on a downstream task.
5. **Prediction** — <<FILL: target variable and models used to measure utility>>.

## Repository structure

- `src/anonml/` — Python package with the code of every stage.
- `scripts/` — one entry-point script per stage.
- `configs/` — YAML files with all experiment parameters.
- `data/` — not versioned; see `data/README.md` to obtain and place the dataset.
- `docs/` — methodology, dataset description, threat model, experiment log.
- `notebooks/` — EDA and results analysis.
- `report/` — report (memoria) and poster sources.

## Getting started

- **Requirements:** Python <<FILL: version, e.g. 3.11>>, <<FILL: GPU needed? yes/no>>.
- **Install:** `conda env create -f environment.yml` and `conda activate anonml`
- **Data:** <<FILL: where to download the dataset and which folder to put it in>>.
- **Run everything:** `python scripts/run_all.py --config configs/` <<FILL: confirm once implemented>>.
- **Run one stage:** `python scripts/run_eda.py`, `run_anonymization.py`, `run_attack.py`, `run_utility.py`, `run_prediction.py`.
- **Expected outputs:** figures in `results/figures/`, tables in `results/tables/`, metrics in `results/metrics/`.

## Team and contributions

| Member | GitHub | Main contributions |
| --- | --- | --- |
| Marco Novellini Blasco | Noveblas | <<FILL: e.g. EDA, data loading, report intro>> |
| Ignacio Ibáñez Micó | nacho-ibanezmico | <<FILL: e.g. anonymization, info loss>> |
| Marcos Aldana Llavero | <<FILL: @user>> | <<FILL: e.g. attack, utility, poster>> |

## Use of generative AI

<<FILL: one or two lines saying AI tools were used to help write code, that every part is understood by the team, and that the report text was written by the team.>>

## Results

<<FILL at the end: 3–5 lines with the headline numbers and a link to the report.>>

## Licence and data

Code under <<FILL: licence>>. The dataset has its own licence: <<FILL: dataset licence and link>>. No patient data is stored in this repository.

# Data

Data files are **not versioned** in this repository (see `.gitignore`). Each team member downloads them locally.

## Heart Disease (Cleveland subset)

- **Source:** UCI Machine Learning Repository, id 45 – https://archive.ics.uci.edu/dataset/45/heart+disease
- **File used:** `processed.cleveland.data`
- **Place it at:** `data/raw/processed.cleveland.data`

### How to get it

1. Download the zip from the page above.
2. Extract it.
3. Copy `processed.cleveland.data` into `data/raw/`. Do not edit or rename it.

### Format

Comma-separated text, **no header row**, missing values written as `?`.

- 303 rows, 14 columns
- Missing values: `ca` (4), `thal` (2)
- SHA-256: `a74b7efa387bc9d108d7d0115d831fe9b414b29ae7124f331b622b4efa0427c8`

| Column | Description |
| --- | --- |
| `age` | Age in years |
| `sex` | 1 = male, 0 = female |
| `cp` | Chest pain type (1–4) |
| `trestbps` | Resting blood pressure (mm Hg) |
| `chol` | Serum cholesterol (mg/dl) |
| `fbs` | Fasting blood sugar > 120 mg/dl (1 = true) |
| `restecg` | Resting electrocardiographic results (0–2) |
| `thalach` | Maximum heart rate achieved |
| `exang` | Exercise-induced angina (1 = yes) |
| `oldpeak` | ST depression induced by exercise relative to rest |
| `slope` | Slope of the peak exercise ST segment (1–3) |
| `ca` | Number of major vessels coloured by fluoroscopy (0–3) |
| `thal` | 3 = normal, 6 = fixed defect, 7 = reversible defect |
| `num` | Diagnosis of heart disease (0 = absence, 1–4 = presence) |

Class distribution of `num`: 0: 164, 1: 55, 2: 36, 3: 35, 4: 13.

### Loading

```python
import pandas as pd

COLUMNS = [
    "age", "sex", "cp", "trestbps", "chol", "fbs", "restecg",
    "thalach", "exang", "oldpeak", "slope", "ca", "thal", "num",
]

df = pd.read_csv(
    "data/raw/processed.cleveland.data",
    header=None,
    names=COLUMNS,
    na_values="?",
)
```

The path is relative to the repository root.

### Credit

The dataset authors ask that publications using the data name the principal investigators:

- Andras Janosi, M.D. – Hungarian Institute of Cardiology, Budapest
- William Steinbrunn, M.D. – University Hospital, Zurich
- Matthias Pfisterer, M.D. – University Hospital, Basel
- Robert Detrano, M.D., Ph.D. – V.A. Medical Center, Long Beach and Cleveland Clinic Foundation
