# Problem statement

## Motivation
The dataset used in this analysis contains sensitive information from a wide range of patients.
Our objective is motivated by achieving protection of the QI while keeping them usable and
release significant analysis/diagnosis of their conditions.

## Research question
How much predictive utility is lost when hospital records are
anonymized with clustering-based microaggregation at a level that resists
re-identification attacks?

## Objectives
1. Anonymize the dataset with K-means microaggregation (and synthetic data from two pretrained generators, TabPFN and Qwen3-1.7B).
2. Attack the anonymized data to measure re-identification risk.
3. Measure information loss and the effect on a prediction task.
4. Compare against two baselines: MDAV microaggregation (no ML) and the original data.

## Input and output
- Input: two public datasets, used in this order:
  1. Heart Disease, Cleveland subset (UCI Machine Learning Repository, id 45).
  2. Cardiovascular Disease dataset (Svetlana Ulianova, Kaggle).
- Output: anonymized dataset + privacy and utility metrics

## Out of scope
Images, free text and differential privacy.

## Glossary
- **Quasi-identifier:** attribute that, combined with others, can identify a person (age, sex, postcode).
- **Sensitive attribute:** what must stay protected (diagnosis).
- **k-anonymity:** every record is indistinguishable from at least k−1 others.
- **Microaggregation:** grouping records into clusters of at least k and replacing values by the cluster centroid.