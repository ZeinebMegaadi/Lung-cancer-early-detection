# Rare-event evaluation report: class imbalance, thresholds, calibration, ablation, fairness

Date: 2026-12-06 · Script: `scripts/rare_event_study.py` · Outputs: [results/rare_event_v1/](../results/rare_event_v1/README.md)

**Scope.** This report covers the class-imbalance strategy comparison, model comparison, threshold selection,
calibration, feature ablation, explainability and subgroup (fairness) analysis. It describes **training-row evidence
only**. The held-out test set (27,962 adults, 111 cases) was not read: `data.load_cohort("train")` refuses test rows.
The approved model `lr_reduced@final_v1+8aa1ec783746` was not refit or changed. Its single held-out evaluation
(2026-12-03) is quoted where relevant, and labelled as such.

## 1. Evaluation sources used in this report

| Label | Population | What it is |
| --- | --- | --- |
| **CV** | 111,565 training adults, 459 cases | 5 participant-grouped stratified folds × 5 repetitions (seeds 42–46), the same folds as final_v1's CV; about 22,300 adults and 92 cases per validation fold |
| **training OOF** | the same rows | final_v1's saved out-of-fold predictions (`results/final_v1/cv/oof_all.csv.gz`) |
| **internal test** | 27,962 held-out adults, 111 cases | final_v1 only, evaluated once on 2026-12-03 (`results/final_v1/test/`) |
| external / temporal | none | not performed; protocol in [TEMPORAL_VALIDATION_PROTOCOL.md](TEMPORAL_VALIDATION_PROTOCOL.md) |

The prevalence is 0.41% in every CV fold (no-skill AP ≈ 0.0041) and 0.40% in the test set (no-skill AP 0.0040). AP
values from the two populations are therefore comparable. Fold scores share training rows, so they are **not
independent**. We report mean, SD, range and the SD of the five repetition means. We do not compute inferential
confidence intervals from repeated folds, and we run no significance tests on them.

## 2. Why accuracy is not a selection metric

Always predicting "no" is 99.59% accurate in every fold and finds no case. In the CV, every unweighted model scored at
a 0.5 threshold also flags almost nobody, so its accuracy is the same 0.9959. The heavily weighted or resampled models
flag thousands of adults at 0.5 and reach only 0.75–0.87 accuracy, even though they find more cases. Accuracy rewards ignoring the rare class. We
therefore rank strategies by:

1. **AP**, the primary ranking metric, reported with the no-skill reference;
2. **log-loss and calibration**, i.e. probability quality;
3. **recall, precision, specificity, F1, MCC and the share of adults flagged**, at a threshold chosen on training
   folds.

## 3. Model-selection policy (written after the results: post hoc)

**Correction (pre-submission audit, 2026-12-06).** An earlier version of this section said the policy was "fixed
before the comparison". That was wrong:

- The qualitative priorities (validity, then AP and recall/precision, then calibration, stability, interpretability)
  come from the project brief, which existed before the study.
- The numeric threshold below (about 0.001 AP) was chosen **after** the fold results were seen.

The rule is therefore post hoc. No result in this report, in particular the regional one (§7), is confirmatory.

A strategy replaces unweighted logistic regression only if all of the following hold:

- it is valid: no leakage, resampling and calibration inside training folds only, no test rows;
- it improves mean AP in a majority of the 25 paired folds, by more than the SD of the repetition means (about 0.001);
- it does not worsen log-loss or calibration (O/E and slope);
- it is not less stable (fold SD);
- it gives an equal or better decision trade-off (precision and share flagged at recall ≈ 0.60);
- if the performance is comparable, the simpler and more interpretable model wins.

## 4. Strategies compared (CV, reduced feature set, 25 folds each)

Thresholds are chosen inside each outer-training part, using 3 inner grouped folds (`recall_0.60` = the highest
threshold with inner recall ≥ 0.60). Logistic-regression C is fixed at final_v1's training-selected 0.1.

| Strategy | AP mean ± SD | ROC-AUC | Log-loss | Cal. slope | O/E | Recall @ thr | Precision @ thr | Flagged % | AP > LR (folds) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| majority class | 0.0041 ± 0.0000 | 0.500 | 0.0267 | n/a | 1.00 | n/a† | 0.004 | n/a† | 0 |
| **LR unweighted (final_v1)** | **0.0244 ± 0.0051** | **0.855** | **0.0229** | **0.99** | **1.00** | **0.61** | **0.020** | **12.5** | — |
| LR, positive weight 5 | 0.0243 ± 0.0052 | 0.855 | 0.0323 | 0.95 | 0.21 | 0.61 | 0.020 | 12.6 | 8 |
| LR, positive weight 20 | 0.0238 ± 0.0051 | 0.854 | 0.0795 | 0.92 | 0.06 | 0.61 | 0.020 | 12.7 | 6 |
| LR, balanced (~242) | 0.0229 ± 0.0044 | 0.853 | 0.4767 | 0.83 | 0.014 | 0.61 | 0.019 | 13.0 | 4 |
| LR balanced + sigmoid recalibration | 0.0228 ± 0.0042 | 0.853 | 0.0231 | 1.03 | 1.00 | 0.61 | 0.019 | 13.1 | 4 |
| LR + random oversampling 1:1 | 0.0230 ± 0.0045 | 0.853 | 0.4768 | 0.83 | 0.014 | 0.61 | 0.019 | 13.0 | 4 |
| LR + random undersampling 10:1 | 0.0234 ± 0.0048 | 0.854 | 0.0929 | 0.94 | 0.05 | 0.61 | 0.020 | 12.6 | 5 |
| Random forest (leaf ≥ 50) | 0.0217 ± 0.0038 | 0.849 | 0.0230 | 1.03 | 1.00 | 0.61 | 0.020 | 12.7 | 7 |
| Random forest, balanced subsample | 0.0211 ± 0.0034 | 0.846 | 0.2753 | 0.92 | 0.02 | 0.64 | 0.019 | 13.9 | 6 |
| XGBoost (E1 default, unweighted) | 0.0223 ± 0.0047 | 0.851 | 0.0232 | 0.81 | 1.00 | 0.62 | 0.018 | 13.9 | 6 |
| XGBoost, scale_pos_weight √ratio (15.6) | 0.0217 ± 0.0041 | 0.848 | 0.0619 | 0.77 | 0.09 | 0.63 | 0.017 | 14.8 | 8 |
| XGBoost, scale_pos_weight ratio (242) | 0.0211 ± 0.0045 | 0.835 | 0.3762 | 0.65 | 0.02 | 0.66 | 0.015 | 17.8 | 1 |
| XGBoost + sigmoid recalibration | 0.0222 ± 0.0046 | 0.853 | 0.0250 | 1.10 | 1.00 | 0.62 | 0.018 | 14.0 | 7 |
| XGBoost + isotonic recalibration | 0.0225 ± 0.0049 | 0.852 | 0.0232 | 0.96 | 1.00 | 0.60 | 0.019 | 13.1 | 10 |
| Age 50–80 & ever smoked (proxy rule) | n/a | n/a | n/a | n/a | n/a | 0.61 | 0.012 | 21.4 | n/a |

† The majority model gives every adult the same score, so a threshold either flags everyone or no one; its decision
metrics carry no information. All values come from `results/rare_event_v1/strategy_summary.csv`. The fold SD of
recall at the threshold is about 0.065 for every strategy.

**Harness check.** The unweighted row reproduces final_v1's saved CV exactly: AP 0.02441 ± 0.00511, ROC-AUC 0.8551
and slope 0.986, as in `results/final_v1/cv/summary.csv`.

### Findings

- **No strategy shows an AP improvement, and none can be shown to be worse either.**
  - Every alternative has a lower mean AP than unweighted LR. None beats it in more than 10 of the 25 folds; the
    regional ablation (§7) is not an imbalance strategy.
  - The 25 folds are 5 repetitions of the same data, so fold "wins" are not independent binomial trials. With the
    Nadeau–Bengio correction for repeated k-fold CV (variance × (1/25 + n_test/n_train = 0.25); saved in
    `results/rare_event_v1/paired_nadeau_bengio.csv`), **every**
    paired AP difference has a 95% interval that includes 0.
  - Upper bounds for the logistic-regression variants are +0.0003 to +0.0013. For the tree models and recalibrated
    XGBoost they are +0.0014 to +0.0040, so a modest gain of up to about 16% of AP cannot be excluded for them, even
    though their point estimates are negative in all 5 repetition means.
  - What the comparison supports is "**no evidence of improvement**", not "proven equivalent".
- **Hyperparameters were not retuned per strategy.**
  - C is fixed at 0.1 for every LR variant. The nested CV chose 0.1 in all 25 folds for unweighted LR, so this is not
    a leak, but weighted variants might prefer another C.
  - The forests and XGBoost use fixed, untuned settings. Historical E2 (nested tuning, 38-feature set) found tuned
    XGBoost and BRF no better than LR.
  - The ranking conclusion is therefore conditional on these settings.
- **Class weights and resampling mostly rescale the probabilities.** Logistic regression ranks almost the same with
  or without weights: with L2 regularisation, a weight changes the coefficients slightly but mostly shifts the
  intercept. AP and decisions at the training-chosen threshold are
  therefore unchanged, but the probabilities are inflated: with balanced weighting or 1:1 oversampling, O/E falls to
  0.014 (predictions about 70 times too high), and log-loss rises 20-fold. **A high-recall configuration does not give
  trustworthy probabilities.** Recall at a fixed probability such as 0.5 rises (0.82 for balanced LR), but only because
  0.5 now means something else. The same recall is available from the unweighted model at a lower threshold.
- **Recalibration undoes the damage but adds nothing.** Sigmoid recalibration of balanced LR restores O/E 1.00 and
  slope 1.03. The result is then a slightly worse copy of unweighted LR.
- **Trees do not help.** Random forests and XGBoost have lower AP. XGBoost is over-confident (slope 0.81). Positive
  weighting makes this worse (slope 0.65, O/E 0.02). Isotonic recalibration of XGBoost restores calibration, but not ranking.
  In 3-fold `CalibratedClassifierCV` on about 367 outer-training cases, each base model sees about 245 cases and each
  isotonic calibrator only about 122. With 11 coarse inputs there is little non-linear structure to find.
- **SMOTE was not run.** 10 of the 11 inputs are categorical one-hot columns. Interpolating them creates fractional
  memberships, such as "0.4 smoker, 0.6 never-smoker", that correspond to no possible respondent. SMOTE-NC on
  almost-all-categorical data reduces to copying the neighbours' categories, which is close to random oversampling, and
  random oversampling was tested directly. It did not help.

### Decision

**Unweighted L2 logistic regression (final_v1) remains the approved model.** It ties or beats every alternative on AP,
has the best log-loss and calibration, is the most stable, and is the most interpretable. No candidate model was
created from this study, so no artifact was saved and nothing was promoted.

## 5. Threshold selection

The threshold policy was fixed in final_v1: `recall_0.60` is the highest threshold whose training out-of-fold
recall is ≥ 0.60, which matches the recall of the age/ever-smoking proxy rule (0.61). With equal recall, the two can be
compared directly on workload and precision. The threshold was chosen on training out-of-fold predictions; the test
set was never used.

Sweep over thresholds (training OOF, final_v1, mean of 5 repetitions; `threshold_sweep_final_v1.csv`):

| Threshold | Recall | Precision | Specificity | F1 | MCC | Flagged % | Note |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.002 | 0.92 | 0.010 | 0.60 | 0.019 | 0.068 | 39.9 | |
| 0.005 | 0.79 | 0.014 | 0.77 | 0.028 | 0.085 | 23.0 | |
| 0.0055 | 0.77 | 0.015 | 0.79 | 0.029 | 0.087 | 21.4 | matched proxy workload |
| **0.00975** | **0.60** | **0.020** | **0.88** | **0.039** | **0.094** | **12.3** | **frozen operating point** |
| 0.0125 | 0.51 | 0.023 | 0.91 | 0.044 | 0.093 | 9.1 | |
| 0.0201 | 0.30 | 0.029 | 0.96 | 0.052 | 0.081 | 4.3 | max F1 |
| 0.05 | 0.02 | 0.026 | 1.00 | 0.022 | 0.019 | 0.3 | |
| 0.5 | 0.00 | n/a | 1.00 | 0.000 | 0.000 | 0.0 | fixed 0.5 flags nobody |

**The trade-off.** No threshold gives both useful recall and useful precision. Finding 60% of reported cases means
flagging about 1 adult in 8; about 49 of every 50 flagged adults are not cases. Maximising F1 finds only 30% of cases.
MCC is highest around the frozen threshold, so that point is defensible as a balance. The data **do not support an
operational threshold for any clinical or screening purpose**. The threshold is a research operating point.

Internal test, frozen threshold (once): recall 0.62 (95% 0.53–0.71), precision 0.020, 12.4% flagged. Proxy rule:
recall 0.67, precision 0.012, 21.8% flagged.

## 6. Calibration

| Source | O/E | Intercept | Slope | Brier |
| --- | --- | --- | --- | --- |
| CV, final_v1 (25 folds) | 1.00 | −0.002 | 0.99 | 0.00406 |
| Internal test, final_v1 (once) | 0.97 | −0.031 | 1.05 | 0.00391 |

- Overall calibration is good, and it is best for the unweighted model. Weighting and resampling destroy it (§4).
- It is **not** good within age bands (training OOF, repetition 0): O/E is 0.41 at ages 18–49 (only 14 cases), 1.10
  at 50–64, 1.20 at 65–74 and 0.92 at 75–85. An earlier follow-up showed that a spline for age does not fix this
  (`results/experimental_v2/`).
- Probabilities are on the **unweighted NHIS sample** scale (0.41%), not the US population's (about 0.31%).
- Isotonic calibration was tried only on XGBoost, where it can do the most good. Each isotonic calibrator was fitted
  on about 122 cases, a third of the about 367 outer-training cases. The result was stable enough on average
  (slope 0.96), but it varied most between folds (slope SD 0.16, the largest of any strategy), and it did not improve
  ranking.

## 7. Feature ablation and reverse causation

Feature groups as defined in `config.FEATURE_SETS`. CV figures are from `results/final_v1/cv/summary.csv` (final_v1's
nested CV); the regional row is from this study (same folds).

| Feature set | Inputs | AP mean ± SD | ROC-AUC | Cal. slope |
| --- | --- | --- | --- | --- |
| age only | age | 0.012 ± 0.001 | 0.793 | 1.02 |
| age + ever-smoking | + smoking_ever | 0.019 ± 0.002 | 0.846 | 1.01 |
| **reduced (primary)** | + sex, race/ethnicity, education, income, e-cigarettes, asthma, hypertension, heart disease, diabetes | **0.024 ± 0.005** | **0.855** | **0.99** |
| full (sensitivity) | reduced + COPD, self-rated health, BMI, current vs former smoking | 0.048 ± 0.007 | 0.895 | 1.01 |
| reduced + regional | reduced + PM2.5, regional smoking rate, regional incidence | 0.026 ± 0.006 | 0.856 | 0.98 |

- **The full set doubles AP, but the gain comes from answers that may be consequences of the diagnosis.** COPD and
  poor self-rated health can follow lung cancer and its treatment; weight loss changes BMI; a diagnosis prompts
  quitting, which makes "former" smoking more common. The full set is therefore an **upper bound**, not an
  early-detection signal. On the internal test (once), AP was 0.066 for the full set versus 0.025 for the reduced set.
- **Age and ever-smoking carry most of the reduced model's signal:** AP 0.019 of 0.024. Permutation importance (§8)
  agrees.
- **Regional variables.** Adding the three region-year variables raised AP by 0.0012 on average. It was higher in
  19 of 25 folds, and log-loss was lower in 17 of 25. The direction is mostly positive, but the corrected interval
  includes zero (below), so the gain is not established. These variables take only 20
  distinct values (4 Census regions × 5 years); they describe where and when a respondent was interviewed, not their
  exposure. Regional lung-cancer incidence is also an ecological version of the outcome.

**Uncertainty (pre-submission audit).** All 5 repetition means are positive (+0.0007 to +0.0020). However, with the
Nadeau–Bengio correction the 95% interval for the AP difference is −0.0009 to +0.0033, and for log-loss −0.00013 to
+0.00006: **the gain is not statistically established.** It is also tiny in practice: decisions at recall 0.60 are
unchanged (precision 0.0201 vs 0.0199). The experiment is exploratory, and the decision rule it was compared against
was written afterwards (§3). **final_v1 is not changed**:
  adding them would change the approved feature set, which needs a new model version and new validation data, because
  the test set has already been used.

  **Recommendation: do not pursue it as a candidate.**
  - The NHIS 2024–2025 temporal set ([protocol](TEMPORAL_VALIDATION_PROTOCOL.md)) has about 265 cases. The internal
    test's AP interval with 111 cases was 0.019–0.040, so a difference of about 0.001 could not be detected there
    either.
  - Using regional variables in 2024–2025 would also need region-year values for those years from three external
    sources, and cancer-registry incidence is published with a lag. Their availability must be checked first; if they
    are not available, the variable cannot be computed honestly.
  - If the team still wants it, pre-register "reduced + regional" as a **secondary, exploratory** analysis, fitted on
    the 2019–2023 training rows with final_v1's procedure before 2024–2025 are opened. Report the paired difference
    with its interval, and never use it to rank the models.

## 8. Explainability

**Permutation importance.** Each input field is shuffled in the validation fold (all its one-hot columns together),
5 times, over the repetition-0 folds. The table reports the drop in AP (`permutation_importance_final_v1.csv`):

| Field | AP drop (mean ± SD) |
| --- | --- |
| age | 0.0129 ± 0.0061 |
| smoking status (ever/never) | 0.0106 ± 0.0046 |
| race/ethnicity | 0.0018 ± 0.0020 |
| education | 0.0012 ± 0.0017 |
| heart disease | 0.0010 ± 0.0030 |
| e-cigarettes | 0.0010 ± 0.0019 |
| asthma, hypertension, income, diabetes, sex | ≤ 0.0005 (within noise) |

*Stability (added 2026-12-15, `results/experimental_v4/permutation_importance_stability.csv`):* repeated over all 25
folds, age ranks first and smoking second in every fold, and they are the only fields whose corrected 95% interval
for the AP drop excludes zero.

- **Coefficients.** Odds ratios per SD of each model column are in `results/final_v1/final/coefficients_lr_reduced.csv`
  and on the website. They are adjusted associations in a cross-sectional survey of survivors.
- **Individual explanations.** The website shows, for one record, coefficient × standardised value per field, i.e.
  how far each answer moves the log-odds from the average training adult. These values add up exactly to the model's
  logit, which is tested. This is defensible for a linear model; no SHAP was needed.
- **Association, prediction, causation.** These are measures of association and predictive contribution. None shows
  that a variable causes lung cancer: the target is a lifetime history, the features are measured after most
  diagnoses, and correlated answers share credit.

## 9. Subgroup (fairness) analysis

Training OOF, repetition 0, at the frozen threshold, with 95% Wilson intervals (`subgroups_final_v1.csv`). This
extends `results/experimental_v2/subgroup_calibration_final_v1.csv` to income and to decision metrics.

| Group | n | Cases | Recall (95% CI) | Precision | Specificity | Flagged % | O/E |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Female | 60,668 | 256 | 0.58 (0.52–0.64) | 0.020 | 0.88 | 12.2 | 1.01 |
| Male | 50,889 | 203 | 0.63 (0.56–0.69) | 0.020 | 0.88 | 12.2 | 0.99 |
| White | 74,901 | 376 | 0.64 (0.59–0.69) | 0.021 | 0.85 | 15.4 | 1.00 |
| Black | 12,095 | 39 | 0.44 (0.29–0.59) | 0.015 | 0.91 | 9.3 | 1.00 |
| Hispanic, Asian, AIAN, AIAN and other, Other or multiple | 703–15,365 each | 1–18 each | — | — | — | — | — |
| Below poverty | 11,420 | 73 | 0.62 (0.50–0.72) | 0.019 | 0.79 | 20.8 | 1.00 |
| Low income | 19,608 | 119 | 0.71 (0.62–0.78) | 0.022 | 0.81 | 19.4 | 1.00 |
| Middle income | 32,896 | 145 | 0.64 (0.56–0.72) | 0.021 | 0.87 | 13.7 | 0.99 |
| High income | 47,641 | 122 | 0.43 (0.35–0.52) | 0.018 | 0.94 | 6.1 | 1.01 |
| Age 18–49 | 48,662 | 14 | — | — | — | 0.1 | 0.41 |
| Age 75–85 | 14,762 | 186 | 0.75 (0.68–0.80) | 0.020 | 0.54 | 46.4 | 0.92 |

- **Groups with fewer than 20 cases support no conclusion.** This includes most race/ethnicity groups and adults
  under 50.
- **Recall differs by income:** 0.43 for high-income adults versus 0.62–0.71 for the other income groups, with
  non-overlapping intervals for high versus low. Precision is similar across groups (about 0.02). Lower-income
  adults are flagged more often; in the training rows they also report ever-smoking (0.41–0.43 vs 0.32) and
  hypertension (0.42 vs 0.32) more often than high-income adults. This describes the inputs, not a cause. The
  uncertainty of the high-income gap under PSU clustering, survey weights and multiplicity is in
  `results/subgroup_uncertainty_v1/` (the interval excludes zero in each case, all post hoc). For the Black group, recall is 0.44 (0.29–0.59) on 39 cases, too few to separate from the overall 0.60.
- **O/E is about 1 for sex, race/ethnicity and income largely by construction:** these are model inputs, and an
  unweighted logistic regression fits each one-hot level's mean. This is not evidence of fairness.
- Race/ethnicity and income are social categories, not biological causes. Differences in a lifetime-history outcome
  mix incidence, survival, access to diagnosis and reporting.
- The analysis is unweighted and internal. **A fairness conclusion would need more cases per group and external
  data.**

## 10. Reproduce

```bash
python scripts/rare_event_study.py --workers 16      # about 9 min on 20 cores; needs data/processed/cohort.csv.gz
```

The script writes only to `results/rare_event_v1/`. `run.json` records the seed, folds, C, negative/positive ratio,
the strategy definitions, the threshold rules, software versions and `test_rows_used: 0`.
