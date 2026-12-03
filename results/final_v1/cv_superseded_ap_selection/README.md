# Superseded CV run (C chosen by inner AP)

First run of `python -m lung_cancer_pipeline cv` (2026-12-03), training rows only. Logistic-regression C was chosen
by mean inner AP with ties -> smaller C. AP depends only on the ranking, so it cannot see how much a C value shrinks
the probabilities; tied C values led to the strongest shrinkage (age-only model: C = 0.001 in 25/25 folds,
calibration slope 4.8). The rule was replaced by mean inner log-loss (a proper scoring rule) BEFORE any final model
was trained or the test set was touched. Kept for transparency; not used in the report's final results.
`summary.csv` was produced by `cv.summarise()` from these fold files.
