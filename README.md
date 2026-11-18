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
- **Install:** create a virtual environment, then `pip install -r requirements.txt` and `pip install -e .`.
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
