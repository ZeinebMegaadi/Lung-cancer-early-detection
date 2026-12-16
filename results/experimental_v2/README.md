# experimental_v2: training-only calibration follow-up (exploratory)

Produced by `python scripts/experimental_v2.py` on 2026-12-04. **final_v1 is unchanged.** No test rows were read, no
model was saved, and nothing here is evaluated on the held-out test set. Every number below is internal (training-row)
cross-validation.

| File | Content |
| --- | --- |
| `subgroup_calibration_final_v1.csv` | final_v1's saved out-of-fold predictions (5 repetitions) by age band, sex and race/ethnicity |
| `age_spline_folds.csv` | 4 candidates × 25 outer folds (the same folds as final_v1) |
| `age_spline_summary.csv` | mean and SD per candidate, and paired log-loss difference vs linear |
| `age_spline_age_bands.csv` | O/E by age band per candidate (mean over repetitions, exact Poisson 95% interval) |
| `run.json` | settings and the harness check |

**Harness check:** refitting the linear candidate on the same folds reproduces final_v1's saved out-of-fold
predictions to 4.8 × 10⁻⁹. The comparison therefore isolates the age term.

## 1. Age-band miscalibration: confirmed, and stable across repetitions

| Age | Adults | Cases | O/E (95%) | O/E range over 5 repetitions |
| --- | ---: | ---: | --- | --- |
| 18–49 | 48,662 | 14 | 0.41 (0.22–0.68) | 0.40–0.41 |
| 50–64 | 28,379 | 99 | 1.09 (0.89–1.33) | 1.08–1.10 |
| 65–74 | 19,488 | 159 | 1.20 (1.02–1.40) | 1.19–1.20 |
| 75–85 | 14,762 | 186 | 0.92 (0.79–1.07) | 0.92–0.92 |

The earlier post hoc numbers (repetition 0 only: 0.41 and 1.20) reproduce. The 18–49 estimate rests on 14 cases, but
its interval excludes 1. The 65–74 interval only just excludes 1. Calibration slope within 75–85: 0.71 (186 cases).

## 2. Restricted cubic splines for age do not fix it

The candidates are final_v1's pipeline with only the age term replaced by a Harrell restricted cubic spline: 3, 4 or 5
knots at the standard percentiles of each training fold's ages. C = 0.1, the value chosen in all 25 final_v1 folds.

| Candidate | Age columns | AP | ROC-AUC | Log-loss Δ vs linear | Folds better | Slope | 18–49 O/E | 65–74 O/E |
| --- | ---: | --- | --- | --- | ---: | --- | --- | --- |
| linear (final_v1) | 1 | 0.0244 | 0.855 | — | — | 0.99 | 0.41 | 1.20 |
| RCS 3 knots | 2 | 0.0240 | 0.853 | +0.00005 | 4/25 | 0.98 | 0.40 | 1.20 |
| RCS 4 knots | 3 | 0.0246 | 0.854 | +0.00003 | 14/25 | 0.98 | 0.47 | 1.14 |
| RCS 5 knots | 4 | 0.0245 | 0.855 | +0.00001 | 18/25 | 0.97 | 0.52 | 1.06 |

No spline improves mean out-of-fold log-loss (the pre-stated selection criterion). AP and ROC-AUC differences are far
inside the fold SD (0.005 and 0.017). More knots move the band ratios towards 1, but under 50 the ratio is still 0.52
(interval excludes 1), and overall slope and intercept drift. **Conclusion:** the linear age term is not the main
cause of the age-band miscalibration. Other explanations remain untested: the age × smoking structure, survivor
dynamics, or a cohort effect. No experimental_v2 model is adopted or saved (`models/experimental_v2/` is deliberately
not created). Any future candidate needs independent validation, such as the protocol in
[docs/TEMPORAL_VALIDATION_PROTOCOL.md](../../docs/TEMPORAL_VALIDATION_PROTOCOL.md).

## 3. Sex and race/ethnicity: read with care

- O/E is 0.96–1.01 in every sex and race/ethnicity group. This is **largely mechanical**: these are one-hot model
  inputs, and a logistic regression's estimating equations force predicted and observed totals to agree within each
  input category in the fitting data. Near-1 O/E here is not evidence of fairness.
- Only the White group (376 cases) and the two sex groups have enough cases for a calibration slope. Black (39 cases)
  is moderate. AIAN (8), AIAN and other (5), Asian (12), Hispanic (18) and Other or multiple (1) are too small to
  support any conclusion. Within-group ROC-AUC ranges 0.84–0.89 where estimable.
- The analysis is unweighted and ignores the NHIS design (strata, PSUs, oversampling of some groups). Survey-weighted,
  design-based subgroup estimates would differ. Subgroup differences in a lifetime-history target can also reflect
  differences in diagnosis, survival and reporting, not in the model. No fairness or clinical-safety claim follows.
