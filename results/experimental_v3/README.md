# experimental_v3: final-report audit follow-up (training rows only, exploratory)

Produced by `python scripts/experimental_v3.py` on 2026-12-15, during the final scientific audit of the report
([docs/FINAL_REPORT_AUDIT.md](../../docs/FINAL_REPORT_AUDIT.md)). **final_v1 is unchanged. No test rows were read
(`test_rows_used: 0`), no model was saved, and nothing was adopted.** Every number is internal (training-row)
cross-validation on final_v1's 25 outer folds, or a re-analysis of saved training out-of-fold predictions.

Harness checks (both asserted by the script): the `linear` candidate reproduces final_v1's saved OOF predictions to
4.8e-9, and `regional3` reproduces the rare-event study's `lr_reduced_regional` fold APs exactly.

| File | Content |
| --- | --- |
| `spec_fold_metrics.csv`, `spec_summary.csv` | 7 specifications x 25 folds; mean, SD and Nadeau-Bengio corrected paired difference vs final_v1's specification (AP, log-loss) |
| `spec_age_bands.csv` | O/E by age band per specification (mean over 5 repetitions; exact Poisson interval) |
| `final_v1_paired_nadeau_bengio.csv` | corrected 95% intervals for final_v1's own paired CV comparisons (from `results/final_v1/cv/fold_metrics.csv`; no fitting) |
| `income_recall_stability.csv` | final_v1 recall at the frozen threshold by income group, all 5 CV repetitions, and the training cases' age and smoking profile |
| `training_cohort_odds_ratios.csv` | descriptive crude and Mantel-Haenszel odds ratios on the corrected training cohort |
| `run.json` | settings, harness checks, wall time |

## Findings

1. **Age x ever-smoking does not explain the age-band miscalibration.** AP +0.00015 (corrected 95% -0.00026 to
   +0.00055), log-loss +0.00004; O/E stays 0.41 at 18-49 and 1.21 at 65-74. Not adopted.
2. **The regional gain is not reproduced by region or year.** Survey year (+0.00003), Census region (+0.00039),
   both (+0.00028) and the full 20-cell region x year term (+0.00030, slope 0.95, worse log-loss) all gain less than
   the three regional variables (+0.00120, interval -0.00090 to +0.00330). The 20-cell term contains every function
   of region-year, including the regional variables, so the regional gain depends on that particular 3-column
   parameterisation; no encoding gives a distinguishable improvement. Not adopted; the regional features stay out.
3. **final_v1's own CV comparisons, with corrected intervals.** Full - reduced AP +0.024 (0.017 to 0.031), clearly
   distinguishable; XGBoost - LR (reduced) -0.0021 (-0.0080 to +0.0039), not distinguishable; reduced - age+smoking
   +0.0057 (0.0009 to 0.0105), small but distinguishable.
4. **The high-income recall gap is stable.** Recall at the frozen threshold is 0.40-0.43 for high-income cases in all
   five repetitions, against 0.62-0.71 for the other groups. High-income cases are about as old as low- and
   middle-income cases (median 74) but fewer ever smoked (71% vs 82-83%), consistent with a model that relies on
   smoking. Descriptive; not a fairness test.
5. **Corrected-cohort associations** (training rows) are close to the midterm EDA (which used all interviews):
   ever-smoking OR 7.3 (5.8-9.3), age-adjusted 5.6; COPD 13.7, smoking-adjusted 8.3; e-cigarettes 1.05 (0.82-1.35).
