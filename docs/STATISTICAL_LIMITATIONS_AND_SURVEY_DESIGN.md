# Statistical limitations and the NHIS survey design

Written 2026-12-15 for the developer handoff. It states what the project's numbers estimate and what they do not, so
that no one reads a sample result as a population estimate. Code references are to `src/lung_cancer_pipeline/`.

## 1. What the project estimates

| Quantity | Population it describes | How it is computed |
| --- | --- | --- |
| Model probabilities | the **unweighted NHIS 2019–2023 sample** (prevalence 0.41%) | unweighted L2 logistic regression (`final.py`) |
| CV metrics (AP, ROC-AUC, calibration, operating points) | the training sample, under repeated grouped 5×5 CV | `cv.py`; mean ± SD over 25 folds; differences between models with the Nadeau–Bengio corrected interval |
| Held-out test metrics | the 20% test split of the same sample | `final.evaluate_test`, run once on 2026-12-03; row bootstrap and PSU-cluster bootstrap intervals, **model held fixed** |
| `*_w` metrics (weighted AP, ROC-AUC, prevalence, precision/recall) | a **sensitivity analysis** that re-weights the sample towards the US adult population | `metrics.ranking(y, p, w)` / `metrics.confusion(..., w)` with `sample_weight = pooled_weight` |
| Subgroup recall and O/E | the training sample, unweighted (headline); weighted and PSU-cluster versions as sensitivity | `scripts/experimental_v4.py`, `scripts/subgroup_uncertainty.py` |

None of these is a design-based estimate of a US population quantity with design-based uncertainty.

## 2. How the survey design variables are handled (verified 2026-12-15)

`data.py` builds them as follows. The code agrees with the CDC guidance it cites.

- **Annual weights.** `WTFA_A` (adult final weight) for 2019, 2021, 2022 and 2023.
- **2020.** The 2020 adult file contains re-interviews of 2019 respondents (`adultlong20`). These rows (10,415) are
  removed, so each person appears once. The remaining 2020 rows take `WTSA_P` from `adultpart20`, the weight for the
  2020 sample without the re-interviews (CDC 2020 Survey Description, Scenario 1).
- **Pooling.** Every weight is divided by 5, the number of pooled years (`pooled_weight = w / len(C.YEARS)`). Weights
  are never model inputs. `pooled_weight > 0` is asserted for every row.
- **Strata and PSUs.** `PSTRAT` and `PPSU` are kept as `pstrat` and `ppsu`. `psu = pstrat_ppsu` identifies a PSU
  within its stratum: 52 strata and 713 PSUs among the training rows. 2019–2023 share one sample design, so the codes
  can be pooled across years. They are never model inputs.
- **The split** is by participant (80/20), not by design. Weights summed within either split do not reproduce
  population totals. Proportions and ratios, which are what the project reports, are unaffected.

## 3. What survey weights do and do not support here

They support:

- a **weighted point estimate** of a metric, as a check that conclusions do not depend on the sample's composition
  (older adults and some groups are over-represented in NHIS);
- the statement that the weighted prevalence is about 0.31% against 0.41% in the sample. Probabilities are
  therefore too high for the population on average.

They do not support:

- **population claims about the model's performance.** The model was fitted unweighted, and the weighted metrics
  carry no design-based standard error.
- **calibration to the population.** The probabilities are on the sample scale. Recalibrating them would be a model
  change that needs research approval.
- **any prospective or individual-risk interpretation.** The outcome is a self-reported lifetime history among
  survivors in a cross-sectional survey, whatever the weighting.

## 4. Remaining variance limitations

1. **CV intervals are not population intervals.** The fold SD and the Nadeau–Bengio corrected interval describe
   variability across training splits of this sample. They do not account for strata, PSUs or weights.
2. **Bootstrap intervals hold the model fixed.** The test-set and subgroup bootstraps resample rows or PSUs, but not
   the model fitting.
3. **The PSU bootstrap is an approximation.** It draws n_h PSUs with replacement in each stratum. A Rao–Wu
   bootstrap (n_h − 1 draws with rescaled weights) would be slightly wider, by about (n_h/(n_h − 1))^½ ≈ 1.04 with
   about 12 PSUs per stratum. It is unweighted unless stated.
4. **Repeated CV is not replication.** All five repetitions score the same 459 training cases. The 122 high-income
   cases are flagged identically in all five repetitions in 89% of cases. Agreement across repetitions shows that a
   result does not depend on one split. It does not narrow the uncertainty from a small number of cases.
5. **Small subgroups.** Ages 18–49 contribute 14 cases, never-smokers 83, high-income adults 122 and Black adults
   39. Five race/ethnicity groups have fewer than 20 cases and support no inference. Categories were not merged.
6. **Multiplicity and timing.** The subgroup comparisons were chosen after the test evaluation, and several were
   examined. The income comparison is also reported with a Bonferroni correction for the four income groups. The
   other subgroup intervals are unadjusted.

### What the design-aware check showed (training rows, `results/subgroup_uncertainty_v1/`)

| Statistic | Rows independent | PSU-cluster bootstrap | Weighted (PSU bootstrap) |
| --- | --- | --- | --- |
| High-income − other recall | −0.22 (−0.32 to −0.12) | −0.32 to −0.14 | −0.18 (−0.29 to −0.08) |
| Never-smoking recall (2/83) | 0.02 (0.01 to 0.08) | 0.00 to 0.06 | 0.07 (0.00 to 0.16) |
| O/E ages 18–49 (14 cases) | 0.41 (0.23 to 0.69) | 0.21 to 0.62 | 0.32 (0.15 to 0.52) |
| O/E ages 65–74 (159 cases) | 1.20 (1.02 to 1.40) | 1.02 to 1.38 | 1.18 (0.97 to 1.40) |

Clustering widens nothing materially at this level, because the cases are spread over many PSUs. Weighting moves two
estimates: the income gap shrinks, and the 65–74 under-prediction no longer excludes 1. All four statements in the
report remain descriptive.

## 5. What a fully design-aware analysis would need

1. **Design-based estimators.** Use Taylor linearisation (R `survey::svydesign(ids = ~psu, strata = ~pstrat,
   weights = ~pooled_weight, nest = TRUE)`, or Python `samplics`) for the weighted prevalence, weighted O/E by
   subgroup, and weighted recall/precision at the frozen threshold. Use domain estimation (`subset()` of the
   design, not of the data) for subgroups.
2. **Replicate-weight or Rao–Wu bootstrap** for AP and ROC-AUC, which have no closed-form linearised variance. Use
   at least 500 replicates, resampled within strata, with weights rescaled.
3. **Model-refitting variability.** For CV-based numbers, nest the design bootstrap around the fitting, or report
   the fixed-model intervals as conditional on the fitted model, as now.
4. **Separate designs.** NHIS 2025 uses a new sample design (46 strata, new PSU coding). Never pool strata across
   designs. Estimate within each design and combine afterwards (see `docs/TEMPORAL_VALIDATION_PROTOCOL.md`).
5. **Pre-registration.** Fix the subgroup list, the metrics and the multiplicity rule before running anything, as
   the temporal-validation protocol does.

None of this changes final_v1. Doing it on the training rows is reporting work. Applying it to the held-out test
rows would be a new use of the test set and needs research approval.
