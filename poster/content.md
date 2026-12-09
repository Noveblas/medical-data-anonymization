# Poster content (draft)

Text blocks for the poster. Copy them into the course template once we have it.
Boxes marked **TODO** wait for the attack and utility results.

## Title
Clustering-based anonymization of medical records: privacy vs. utility on Heart Disease Cleveland

## 1. Problem
- Hospital records hold quasi-identifiers (age, sex, blood pressure, cholesterol...) that can re-identify patients when combined.
- Goal: release a dataset that resists re-identification while keeping it useful for predicting heart disease.
- Research question: how much predictive utility is lost when records are anonymized at a level that resists re-identification attacks?
- Data: UCI Heart Disease, Cleveland subset (303 patients, 14 columns); train split of 212 rows.

## 2. Method (three levels)
1. **Basic: K-means microaggregation (our code).** Cluster the scaled quasi-identifiers into groups of at least k records (k = 3, 5, 10) and replace each value by its group centroid, which gives k-anonymity.
   Baseline without ML: **MDAV** microaggregation.
2. **Medium: TabPFN generator.** Pretrained tabular foundation model, used unsupervised with the training set as context, generates 212 synthetic patients.
3. **High: Qwen3-1.7B LLM** generates synthetic rows as text in three variants:
   (c) column descriptions only, (a) descriptions + 10 real example rows, (b) after LoRA fine-tuning on the 212 training rows.

Evaluation of every release:
- **Information loss** IL = 100 * SSE/SST on the scaled quasi-identifiers (microaggregation).
- **DCR**: mean distance from each synthetic row to its closest real record, plus exact copies (synthetic data).
- **Privacy attack**: TODO (record linkage / attribute inference, re-identification rate).
- **Utility**: TODO (classifier trained on anonymized data, tested on real test set, vs. original data).

## 3. Results
Figure: `figures/info_loss_vs_k.png`
- Information loss grows with k: K-means 9.4 / 12.8 / 24.4 % for k = 3 / 5 / 10.
- MDAV is slightly better at k = 3 and 5 (8.0 / 12.2 %), K-means is better at k = 10 (24.4 vs 28.2 %).

Figure: `figures/synthetic_dcr.png`
- TabPFN (2.28) and Qwen (c) (2.65) stay as far from real patients as real patients are from each other (2.21), with no exact copies.
- Qwen (a) memorizes the examples it is shown: DCR 0.87 and 95 of 212 rows are exact copies of real patients, so it is not private.
- Qwen (b) with LoRA lands just below the reference (2.03) with no copies.

TODO: re-identification rate and downstream accuracy/AUC table for every method vs. the original data.

## 4. Conclusions
- Our K-means microaggregation matches the classic MDAV baseline and scales better at large k.
- Pretrained generators can produce synthetic patients without copying real ones, but only if no real rows go into the prompt: few-shot prompting leaks the data.
- TODO: privacy/utility trade-off sentence once attack and utility numbers are in.

**Limitations:** small dataset (303 patients), one random seed, DCR is a proxy for privacy and not a formal guarantee.

## References
- Domingo-Ferrer & Mateo-Sanz (2002), Practical data-oriented microaggregation for statistical disclosure control (MDAV).
- Hollmann et al. (2025), Accurate predictions on small data with a tabular foundation model, Nature (TabPFN).
- Qwen Team (2025), Qwen3 technical report.
- Janosi et al. (1988), Heart Disease dataset, UCI Machine Learning Repository.
