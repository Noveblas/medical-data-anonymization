# Data

Data files are **not versioned** in this repository (see `.gitignore`). Each team member downloads them locally.

## Heart Disease (Cleveland subset)

- **Source:** UCI Machine Learning Repository, id 45 – https://archive.ics.uci.edu/dataset/45/heart+disease
- **Licence:** CC BY 4.0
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

The path is relative to the repository root. In the project code, use
`anonml.data.load_raw(cfg)` instead: it reads the same settings from
`configs/data.yaml` and `validate_raw` checks rows, columns, codes and SHA-256.

### Column roles (`configs/data.yaml`)

| Role | Columns |
| --- | --- |
| Direct identifiers | none |
| Quasi-identifiers | `age`, `sex`, `trestbps`, `chol`, `fbs` |
| Sensitive attribute | `num` |
| Numeric | `age`, `trestbps`, `chol`, `thalach`, `oldpeak`, `ca` |
| Categorical | `sex`, `cp`, `fbs`, `restecg`, `exang`, `slope`, `thal` |
| Target | `num`, binarized as `num_bin` = 1 if `num` > 0 |

### Processed data (output of `anonml-eda`)

Written to `data/processed/cleveland/` (not versioned):

- `train.csv`, `val.csv`, `test.csv` — 70 / 15 / 15 % split, stratified by `num_bin`
  (212 / 45 / 46 rows), with missing values filled and the extra column `num_bin`.
- The first column, `row_id`, is the original row number (0-based) in the raw file.
  It is not a patient identifier; it only lets us trace a record back (needed to
  evaluate re-identification attacks). Drop it before training or anonymizing.
- `imputation.json` — fill values (mode of `ca` and `thal`) learned on the train split only.

### Credit (Cleveland)

The dataset authors ask that publications using the data name the principal investigators:

- Andras Janosi, M.D. – Hungarian Institute of Cardiology, Budapest
- William Steinbrunn, M.D. – University Hospital, Zurich
- Matthias Pfisterer, M.D. – University Hospital, Basel
- Robert Detrano, M.D., Ph.D. – V.A. Medical Center, Long Beach and Cleveland Clinic Foundation

## Cardiovascular Disease (Ulianova)

- **Source:** Kaggle, "Cardiovascular Disease dataset" by Svetlana Ulianova –
  https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset
- **Licence:** listed as "Unknown" on Kaggle (checked on 2026-12-23); the data is not redistributed here
- **File used:** `cardio_train.csv`
- **Place it at:** `data/raw/cardio_train.csv`

### How to get it

1. Download the zip from the page above (a free Kaggle account is needed).
2. Extract it.
3. Copy `cardio_train.csv` into `data/raw/`. Do not edit or rename it.

### Format

Semicolon-separated text (`;`), **with a header row**, no missing values.

- 70,000 rows, 13 columns
- SHA-256: `21a705d23381b0dfd6a6416da701b490744f1fc3b47e9ff3db3968c420ffa10c`

| Column | Description |
| --- | --- |
| `id` | Patient id (direct identifier, dropped) |
| `age` | Age in **days** (converted to whole years when cleaning) |
| `gender` | 1 = woman, 2 = man |
| `height` | Height (cm) |
| `weight` | Weight (kg) |
| `ap_hi` | Systolic blood pressure (mm Hg) |
| `ap_lo` | Diastolic blood pressure (mm Hg) |
| `cholesterol` | 1 = normal, 2 = above normal, 3 = well above normal |
| `gluc` | Glucose: 1 = normal, 2 = above normal, 3 = well above normal |
| `smoke` | Smoker (1 = yes) |
| `alco` | Alcohol intake (1 = yes) |
| `active` | Physical activity (1 = yes) |
| `cardio` | Cardiovascular disease (0 = absence, 1 = presence) |

Class distribution of `cardio`: 0: 35,021, 1: 34,979.
The raw file has impossible values (e.g. `ap_hi` from -150 to 16,020, `height` from 55 cm),
removed by the cleaning rules of the config.

### Loading

```python
import pandas as pd

df = pd.read_csv("data/raw/cardio_train.csv", sep=";")
```

In the project code, use `anonml.data.load_raw(cfg)` with
`cfg = load_config("configs/ulianova/data.yaml")`; `validate_raw` checks rows, columns,
codes and SHA-256.

### Cleaning and column roles (`configs/ulianova/data.yaml`)

Cleaning (in this order, nothing is learned from the data): drop `id`, drop exact duplicated
rows, convert `age` to whole years (`floor(days / 365.25)`), drop rows with `ap_hi` outside
[80, 250], `ap_lo` outside [40, 160], `height` outside [120, 220], `weight` outside [30, 200],
or `ap_lo` > `ap_hi`. Then a random subsample of 7,000 rows, stratified by `cardio`
(seed 42), is drawn before the split.

| Role | Columns |
| --- | --- |
| Direct identifiers | `id` (dropped) |
| Quasi-identifiers | `age`, `gender`, `height`, `weight` |
| Sensitive attribute | `cardio` |
| Numeric | `age`, `height`, `weight`, `ap_hi`, `ap_lo` |
| Categorical | `gender`, `cholesterol`, `gluc`, `smoke`, `alco`, `active` |
| Target | `cardio` (already binary) |

### Processed data (output of `anonml-eda --config configs/ulianova/data.yaml`)

Written to `data/processed/ulianova/` (not versioned): `train.csv`, `val.csv`, `test.csv`
(4,000 / 1,500 / 1,500 rows of the 7,000-row subsample, stratified by `cardio`).
`row_id` is the original row number (0-based) in the raw file, as for Cleveland.

Synthetic files (`data/anonymized/ulianova/tabpfn.csv`, `qwen_c.csv`, `qwen_a.csv`,
`qwen_b.csv`; 4,000 rows each, the size of train, generated in batches of 500 kept in
`data/anonymized/ulianova/batches/`) have the 12 processed columns (no `id`, `age` in years, `cardio`
generated directly) and no `row_id`.
