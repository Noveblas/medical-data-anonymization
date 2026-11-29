# Project context
Machine Learning course project (4th-year Physics, team of 3):
anonymization of medical records using clustering (microaggregation,
K-means as baseline), then a privacy attack and a utility evaluation.
Using only anonymization is not enough: it must be attacked and measured.

## Course requirements
- The ML anonymization code must be our own (pretrained models allowed).
- Compare against at least one simple baseline.
- Python, commented and reproducible. README with run instructions and task split.
- We must understand every part of the code.
- Do not write the text of the report.

## Data
1. Heart Disease Cleveland (UCI): current dataset.
2. Cardiovascular Disease (Ulianova): later.
Raw data goes in data/raw/ and is never modified or committed.

## Conventions
- Conda env "anonml" (Python 3.11); run modules via pyproject.toml scripts.
- Logic in src/anonml/, settings in configs/, experiments in results/experiments.csv.
- Team uses Mac and Windows.
- Code and docs in English; explain things to us in Spanish.
- One branch per phase. Never commit to main; ask before pushing.

## Deliverables and deadline
- Final delivery and poster presentation: 14-16 Dec 2026 (tentative, confirm on Canvas).
- Code, report (PDF, max 5 pages, given LaTeX template), README and poster.
- The poster is not built in this repo.
- Quantitative metrics, qualitative examples and error analysis are required.
- Log every experiment in results/experiments.csv.

## Working rules
- Check the actual repository before assuming anything about it.
- Student-level project: prefer simple solutions over professional tooling.
- Work only on the current phase; do not start the next one without confirmation.
- Ask before making methodological decisions or adding dependencies.
- Run the code and tests before saying something works.
- Split data before fitting anything, to avoid leakage.