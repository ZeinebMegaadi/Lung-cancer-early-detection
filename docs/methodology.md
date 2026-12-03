# Methodology (final pipeline, run `final_v1`)

This file is the short reference. The full rationale and results are in the research report (Sections 3, 5 and 8).
All settings live in `src/lung_cancer_pipeline/config.py`; any change there is a methodology change and needs an
entry in the change log below.

## Framing

Cross-sectional identification and risk profiling of adults **reporting** a lifetime lung-cancer diagnosis
(`CANEV_A == 1 and LUNGCAN_A == 1`). This is not early detection, diagnosis or future-risk prediction.

## Cohort

- One row per participant: the 10,401 2020 re-interview rows of 2019 adults are removed.
- 139,527 adults / 570 cases. Train 111,565 / 459; test 27,962 / 111 (midterm split, unchanged).
- Asserted by `build-cohort`, tested in `tests/test_data.py`.

**Recent-diagnosis cases** (interview age − `LUNGAGETC_A`, both top-coded at 85):

| Group | Rule | Cases |
| --- | --- | ---: |
| ≤ 2 years | exact difference, interview age < 85 | 219 |
| > 2 years | exact difference > 2, or a lower bound > 2 at age 85+ | 321 |
| undeterminable | age not ascertained, or 85+ with lower bound ≤ 2 | 30 |

The sensitivity cohort keeps the non-cases and the ≤ 2-year cases. The other cases are excluded, never relabelled.

## Features

- **Primary (reduced, less reverse-causation-prone):** age, sex, race/ethnicity, education, income, ever-smoking
  (Ever/Never/Unknown), e-cigarette, asthma, hypertension, heart disease, diabetes.
- **Full (sensitivity):** reduced with ever-smoking replaced by smoking status (Current/Former/Never/Unknown), plus
  COPD, self-rated health and BMI.
- **References:** age only; age + ever-smoking.
- **Excluded:** regional PM2.5, regional smoking rate and regional incidence; the rule-derived screening flags.
- **Missing answers:** an explicit `Unknown` category; missing age is imputed with the fit rows' median.

## Model and preprocessing

One scikit-learn `Pipeline`, fitted on the fit rows only:

1. derive ever-smoking;
2. median-impute age;
3. one-hot encode with the schema's fixed categories;
4. standardise (LR only);
5. model.

The models are:

- **Primary:** unweighted L2 logistic regression, `lbfgs`. C ∈ {0.001, 0.01, 0.1, 1, 10, 100}, chosen by the lowest
  mean log-loss (ties → smaller C).
- **Sensitivity:** XGBoost with the E1 default (300 trees, depth 4, learning rate 0.05), unweighted, untuned.

## Validation

- **Outer folds:** repeated grouped stratified CV, 5 folds × 5 repetitions (seeds 42–46). Repetition 0 is the
  E1/E2/E3 folds.
- **Inner folds:** 3 grouped folds on the outer-training rows only. C is chosen there; the thresholds are chosen on
  the inner out-of-fold predictions.
- **Scoring:** one refit on the outer-training rows, scored once on the outer fold.
- **Reporting:** mean, SD, range and the SD of the repetition means. Fold scores are not independent, so there are no
  significance tests.
- **Final model:** the same procedure on all training rows (rep-0 folds for C and thresholds), then one fit.

## Thresholds (training-side only)

| Rule | Definition |
| --- | --- |
| `recall_0.60` | **Primary.** The highest threshold with recall ≥ 0.60 (the proxy's recall). |
| `matched_workload` | The highest threshold flagging the proxy's share (21.4%). |
| `max_f1` | The highest F1; ties → higher threshold. |
| `fixed_0.5` | Reference only. |

## Metrics

- **Ranking:** AP (primary; no-skill = prevalence) and ROC-AUC.
- **Calibration:** O/E, intercept, slope, Brier and scaled Brier, and reliability by decile.
- **Operating points:** TP/FP/FN/TN, precision, recall, specificity, F1, number and % flagged.
- **Survey-weighted AP, ROC-AUC, precision and recall:** a sensitivity only, not design-based.
- **Comparator:** the USPSTF-age/ever-smoking proxy (age 50–80 and ever smoked), compared at matched recall and
  matched workload only.

## Test evaluation (done once, 2026-12-03)

- **Models:** the frozen artifacts `lr_reduced` (primary), `lr_full` and `xgb_reduced` (pre-specified
  sensitivities), each with its frozen thresholds. The recent-diagnosis subgroup is evaluated for the primary model.
- **Uncertainty:** a stratified row bootstrap and a PSU-cluster bootstrap within strata, 2,000 resamples each. Both
  treat the model as fixed.
- **Single use:** a lock file prevents a second run.

## Change log (post hoc decisions, all before any test use)

| Date | Change | Why |
| --- | --- | --- |
| 2026-12 (E3) | LR outer fold 2: configuration 18 → 12 | Non-converged inner fits. Configuration 18 is kept as a sensitivity analysis. |
| 2026-12-03 | Final pipeline C selection: inner AP → inner log-loss | AP cannot distinguish C values, and its tie-break over-shrank probabilities (age-only slope 4.8). Found on training rows only; the superseded run is kept in `results/final_v1/cv_superseded_ap_selection/`. |
| 2026-12-03 | Recent-diagnosis definition made exact for top-coded ages | The audit's counts mixed two denominators. The new rule reproduces its 219 cases and classifies all 570. |
