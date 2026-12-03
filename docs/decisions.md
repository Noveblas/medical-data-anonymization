# Decisions log

| Date | Decision | Reason | Who |
| --- | --- | --- | --- |
| 2026-10-28 | Medical records instead of faces | <<FILL>> | Team |
| 2026-10-28 | K-means as base anonymization method | <<FILL>> | Team |
| 2026-11-29 | Binarize the target: `num_bin` = 0 if `num` = 0 (no disease), 1 if `num` = 1–4 (disease). `num` is kept | Usual practice with the Cleveland data; gives balanced classes (164 / 139), while classes 3 and 4 alone are too small (35, 13) | Team |
| 2026-11-29 | Quasi-identifiers: `age`, `sex`, `trestbps`, `chol`, `fbs` | Attributes an attacker can learn from other sources (demographics, routine check-up or lab results). With all five, 100 % of the records are unique (min k = 1) | Team |
| 2026-11-29 | Sensitive attribute: `num` (diagnosis) | It is what must stay protected; it is also the prediction target | Team |
| 2026-11-29 | `ca` (number of vessels, 0–3) is numeric; the other coded columns are categorical | `ca` is an ordered count; the codes of the others are labels | Team |
| 2026-11-29 | No direct identifiers to drop | The Cleveland file has no name or patient id | Team |
| 2026-11-29 | Missing values (`ca` 4, `thal` 2): fill with the mode, learned on the train split only | Only 6 rows (2 %); keeps every record; computing the mode on train avoids leakage | Team |
| 2026-11-29 | Split 70 / 15 / 15, stratified by `num_bin`, seed 42 | Keeps the class balance in the small validation and test sets (~45 rows) | Team |
| 2026-11-29 | Global quality checks and descriptive pre-anonymization privacy use the full cleaned data; correlations and comparisons by diagnosis use train only. Both views use data before imputation | Predictive decisions should not use validation or test records. The full-data privacy metrics are descriptive, not an attack result or a comparison on the anonymized train split | Team |
| 2026-11-29 | Outliers are reported, not removed | Values are clinically plausible (e.g. `chol` 564). They are kept through anonymization and their distortion is studied in the error analysis | Team |
| 2026-11-29 | `results/figures/` and `results/tables/` are not committed | They are regenerated with `anonml-eda` | Team |
| 2026-11-29 | `environment.yml` pins scientific libraries to major.minor | Same results on Mac and Windows | Team |
