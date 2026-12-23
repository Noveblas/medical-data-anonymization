# Project context
Machine Learning course project (4th-year Physics).
Topic: anonymization of medical records using clustering (microaggregation),
followed by a privacy attack and a utility evaluation (downstream task).
Anonymizing alone proves nothing: privacy and utility must both be measured.

## Methods
- Main method: microaggregation based on K-means.
- Non-ML baseline: MDAV. Reference: the original data.
- Synthetic data from pretrained models: TabPFN and Qwen3-1.7B (three variants).
- Not implemented: K-medians, K-medoids, DBSCAN, Kernel K-means.

## Course requirements
- The ML anonymization code must be our own (pretrained models allowed).
- Python, commented and reproducible.
- README with run instructions and who did what.
- Quantitative metrics, qualitative examples and error analysis.
- 2-4 relevant papers as references. Never invent a reference.
- We must be able to explain every part of the code.
- Do not write the text of the report.

## Deliverables and deadline
- Code and README.
- Report (PDF, at most 5 pages without references); sources in report/.
- Poster; it is not built in this repo.
- Final submission: 14-16 December 2026 (tentative dates of the course guide).

## Team
- 3 students, 3-4 hours per week each, new to this topic.
- Mac and Windows (PowerShell), VS Code. GPUs available: RTX 5060/5070.

## Data
1. Heart Disease Cleveland (UCI): configs/.
2. Cardiovascular Disease (Ulianova): configs/ulianova/, 7,000-row subset.
Raw data goes in data/raw/ and is never modified or committed.

## Conventions
- Conda env "anonml" (Python 3.11); run modules via pyproject.toml scripts.
- Logic in src/anonml/, settings in configs/.
- Log every experiment in results/experiments.csv.
- Code and docs in English; explain things to us in Spanish.
- One branch per phase. Never commit to main; ask before pushing.

## Working rules
- Check the actual repository before assuming anything about it.
- Prefer simple solutions over professional tooling.
- Work only on the current phase; wait for confirmation before the next one.
- Ask before making methodological decisions or adding dependencies.
- Split data before fitting any predictive step, to avoid leakage.
- Run the code and tests before saying something works.

Raw files: data/raw/processed.cleveland.data (no header, "?" = missing, target "num")
and data/raw/cardio_train.csv (";" separator, header, target "cardio").
Read data/README.md for column descriptions before working with the data.