# experimental_v4: research-quality follow-up (training rows only, exploratory, post hoc)

Produced by `python scripts/experimental_v4.py` on 2026-12-15 (wall time about 94 s). **final_v1 is unchanged. No
test rows were read (`test_rows_used: 0`), no model was saved, its threshold was not changed, and nothing was
adopted.** Every number is internal cross-validation on final_v1's 25 outer folds (5 x 5, seeds 42-46; fold
assignment checked against `results/final_v1/cv/oof_all.csv.gz`) or a re-analysis of final_v1's saved training
out-of-fold (OOF) predictions. Harness check: the `linear` candidate reproduces final_v1's saved OOF predictions to
4.8e-9.

| File | Content |
| --- | --- |
| `age_band_by_repetition.csv` | per repetition and age band: n, cases, expected, O/E (exact Poisson 95%), observed - expected, within-band slope and intercept (>= 50 cases), ROC-AUC |
| `age_band_boundary_sensitivity.csv` | 5 band schemes (report, ten-year, screening-oriented, shifted -5, shifted +5): O/E per band, mean and range over repetitions |
| `age_band_other_models.csv` | O/E by report band for the other saved CV models (age only, age + smoking, full, XGBoost) |
| `age_band_by_smoking.csv` | O/E by age band x ever/never smoking |
| `figures/calibration_by_age_band.png` | calibration curves within each age band (repetition 0) |
| `ageband_candidates_*.csv` | calibration experiment: final_v1 spec + one-hot age bands (4 report bands, or 7 ten-year bands); fold metrics, summary with Nadeau-Bengio corrected paired differences, band O/E on both schemes |
| `subgroup_decisions.csv` | income and race/ethnicity at the frozen threshold: TP/FN/FP/TN, recall/precision/specificity (Wilson 95%), O/E, ROC-AUC, recall range over repetitions, reliability label |
| `income_recall_difference.csv` | recall of each income group vs all others (Newcombe 95%) |
| `income_fold_recall.csv` | recall per income group across the 25 validation folds; folds where high income is below the others |
| `income_threshold_sensitivity.csv` | recall and share flagged by income group at 6 thresholds (descriptive; the frozen threshold is not changed) |
| `income_recall_by_stratum.csv` | recall by income within ever/never smoking and age < 65 / >= 65 |
| `income_case_profile.csv` | age, smoking and median predicted risk of cases by income group |
| `permutation_importance_folds.csv`, `permutation_importance_stability.csv` | permutation importance in every one of the 25 folds; rank stability and corrected intervals |
| `run.json` | settings, harness check, wall time |

## Findings

1. **Age-band miscalibration is real for this model and does not depend on the band cut points.** O/E at 18-49 is
   0.40-0.41 in all five repetitions (14 cases; 95% 0.22-0.68) and 1.19-1.20 at 65-74. With every scheme tested the
   youngest band is over-predicted (interval below 1 in 4 of 5 schemes; the exception is ten-year 18-29 with 2
   cases), the sixties under-predicted (60-69: 1.29, 1.08-1.52) and 80-85 over-predicted (0.82, 0.67-0.99).
2. **The other logistic regressions show it too; XGBoost does not.** Under-50 O/E: age only 0.41, full set 0.39,
   XGBoost (reduced) 0.97. XGBoost is worse calibrated globally (slope 0.81).
3. **Age-band indicators reduce it without improving fit.** Ten-year indicators (the non-circular test, judged on the
   report bands) bring 18-49 O/E to 0.86; log-loss -0.00005 (corrected 95% -0.00020 to +0.00011), AP +0.0000, global
   slope 0.96. With the 4 report bands, band O/E near 1 is by construction (0.84 at 18-49). Not adopted: no
   out-of-fold improvement, post hoc, and fixing one band is not a reason to change a frozen model.
4. **The high-income recall gap is stable and is not a sample-size artefact.** Recall 0.43 (0.35-0.52) vs 0.66 for
   the other groups combined; difference -0.22 (Newcombe 95% -0.32 to -0.12); lower in 24 of 25 folds (about 24
   high-income cases per fold) and in all 5 repetitions. O/E 1.01 (by construction). Within-group ROC-AUC is similar
   (0.85 vs 0.80-0.87).
   > **Correction (handoff audit, 2026-12-15).** "Not a sample-size artefact" overstates this. The repetitions and folds
   > re-use the same 122 high-income cases (89% are flagged identically in all five), so their agreement shows the gap
   > is not tied to one split; it is not independent replication. The sampling uncertainty is the interval, which
   > excludes zero under independent-row, PSU-cluster, weighted and Bonferroni-adjusted versions
   > (`results/subgroup_uncertainty_v1/`). The original text above is kept as written.
5. **Why the model flags fewer high-income adults (description, not cause).** Prevalence is lower (0.26% vs
   0.44-0.64%) and fewer of their cases ever smoked (71% vs 82-83%), so their predicted risks are lower (median for
   cases 0.0082 vs 0.0132-0.0156) and one threshold flags 6.1% of them against 13.7-20.8%. The gap narrows but stays
   among ever-smokers (0.61 vs 0.70-0.85) and among adults aged 65+ (0.52 vs 0.76-0.79), and at every threshold
   from 0.005 to 0.02. This is not a fairness assessment and says nothing about diagnosis, survival or reporting.
6. **Never-smokers:** 2 of 83 never-smoking cases are flagged at the frozen threshold (repetition 0).
7. **Race/ethnicity:** only White (376 cases) and Black (39, low) adults reach 20 cases; Hispanic (18), Asian (12),
   AIAN (8), AIAN and other (5) and Other or multiple (1) support no inference.
8. **Permutation importance is stable for the two inputs that matter.** Age ranks first and smoking second in all 25
   folds; they are the only fields whose corrected interval for the AP drop excludes zero. Importance is predictive
   reliance, not causation.

All subgroup analyses are unweighted and ignore the survey design.
