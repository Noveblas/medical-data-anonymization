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

### Credit

The dataset authors ask that publications using the data name the principal investigators:

- Andras Janosi, M.D. – Hungarian Institute of Cardiology, Budapest
- William Steinbrunn, M.D. – University Hospital, Zurich
- Matthias Pfisterer, M.D. – University Hospital, Basel
- Robert Detrano, M.D., Ph.D. – V.A. Medical Center, Long Beach and Cleveland Clinic Foundation
