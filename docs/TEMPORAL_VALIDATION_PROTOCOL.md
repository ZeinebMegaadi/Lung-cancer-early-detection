# Temporal validation: readiness check and proposed protocol (NHIS 2024–2025)

Status: **proposed, not run.** Written 2026-12-04, before any model was applied to these data. Committing this file
fixes the plan. Any deviation must be recorded in the change log at the end, with its reason, before the evaluation.

## 1. What was checked (2026-12-04)

The only source is the official CDC/NCHS FTP and documentation pages. The two adult CSV files were downloaded to a
temporary folder and inspected for **column names, code sets, row counts and case counts only**. No model was
applied, and no predictor–outcome relationship was looked at.

| | NHIS 2024 | NHIS 2025 |
| --- | --- | --- |
| File | `NHIS/2024/adult24csv.zip` (5,543,360 bytes; dated 2025-06-30) | `NHIS/2025/adult25csv.zip` (3,579,199 bytes; dated 2026-08-25) |
| SHA-256 (as downloaded) | `5f926b2e…abdaf` | `94d5477f…72570` |
| Sample adults | 32,629 | 24,215 |
| `CANEV_A = 1` and `LUNGCAN_A = 1` | 145 | 120 |
| All 23 raw variables the cohort uses | present | present |
| Code sets of the 13 categorical predictors | identical to 2023 | identical to 2023 |
| `LUNGAGETC_A` top-code | 85 | 85 |
| Design variables | `PSTRAT` 52 strata, `PPSU` ≤ 153 (as 2019–2023) | **46 strata, new PSU coding (new sample design)** |

The 23 variables are `SRVY_YR HHX WTFA_A PSTRAT PPSU AGEP_A SEX_A HISPALLP_A EDUCP_A RATCAT_A PHSTAT_A BMICAT_A
SMKCIGST_A ECIGEV_A COPDEV_A ASEV_A HYPEV_A CHDEV_A DIBEV_A CANEV_A LUNGCAN_A LUNGAGETC_A NUMCAN_A`. Full SHA-256:
2024 `5f926b2ec0af508fa84ebc791c83bfefa6f020724754aab599004706981abdaf`, 2025
`94d5477ffc3a03e292a3000da8eb5ad71626ae8032bbaa98c9711b7a3b572570`.

**Not verified** (the codebooks and survey descriptions could not be read automatically). These must be checked by a
person before step 3 below:

- question wording or routing changes for the cancer, smoking and chronic-condition items;
- whether 2024/2025 contain re-interviews of earlier respondents (as 2020 did), or linkage files;
- interview-mode or weighting changes;
- the 2025 design change and the variance-estimation guidance for 2025 and for pooling across designs.

No 2026 data file is listed. The 2026 documentation page lists only questionnaires.

**Verdict:** the target and every predictor can be reconstructed with the existing mapping. The data are suitable in
principle for a temporal validation, pending the four checks above. NHIS 2024–2025 has never been used by this
project, so it is the untouched evaluation set that final_v1 lacks.

## 2. What it can and cannot show

It can show whether final_v1's ranking and calibration hold for **later survey years of the same population**
(temporal transport). It cannot remove any limitation of the design: the target is still a self-reported lifetime
history among survivors, features are still reported at interview, and it is not external validation in a different
population or a clinical setting.

## 3. Protocol

1. **Freeze.** Evaluate final_v1 as it is: `lr_reduced` (primary), `lr_full` and `xgb_reduced`, with their committed
   artifacts and frozen thresholds. Do not refit or retune anything. experimental_v2 is not a candidate (no spline was
   adopted).
2. **Cohort.** Apply the cleaning mapping of `scripts/build_clean_dataset.py` and the target rule of
   `data.target_from_codes` to 2024 and 2025 only. Write a **separate** file (e.g. `data/processed/temporal_2024_2025.csv.gz`)
   so the 2019–2023 cohort and its hashes are untouched. Same eligibility: sample adults with a known `CANEV_A` /
   `LUNGCAN_A`; unknown answers become `Unknown`. Remove re-interviews if any exist (check in step 1 of §1).
3. **Comparability table** (before scoring). Distribution of every predictor, missingness and prevalence by year, next
   to the 2019–2023 training rows (TRIPOD+AI 20c).
4. **Single evaluation**, once, under a lock file, as `evaluate-test` does. Report per year and pooled:
   - AP, ROC-AUC;
   - O/E, calibration intercept and slope, Brier and scaled Brier;
   - the operating point at the frozen threshold (flagged %, recall, precision, specificity), with the age/ever-smoking
     proxy as comparator;
   - O/E by age band;
   - recent-diagnosis subset (≤ 2 years);
   - row bootstrap and PSU-cluster bootstrap **within year**: strata from different designs are never pooled.
5. **Interpretation rules, fixed now.**
   - Prevalence differs from the training sample (about 0.44% and 0.50% raw versus 0.41%), so O/E ≠ 1 is expected and
     is reported, not "corrected".
   - A recalibration-in-the-large or logistic recalibration may be fitted **on 2024 only** and assessed on 2025, as a
     separately labelled secondary analysis (TRIPOD+AI 12f/24). It does not replace final_v1.
   - With about 265 cases in total, intervals will be wide. Report them; do not rank models on point estimates.
6. **Reporting.** A new results folder (`results/temporal_v1/`), a dated entry in `docs/methodology.md`, and the
   commit hash of this protocol cited in the write-up.

## 4. Additions fixed before any evaluation (2026-12-15, handoff audit)

Nothing in §1–§3 is changed. These additions close gaps that a new researcher would otherwise have to decide alone.
They were written before final_v1 was applied to any 2024–2025 row. A research lead must sign them off (name and
date in the change log) before step 4 of §3 runs.

**4.1 Inclusion and exclusion.** Include sample adults aged 18 or over for whom `data.target_from_codes` gives 0 or 1:
`CANEV_A = 2`, or `CANEV_A = 1` with `LUNGCAN_A` 1 or 2. Exclude every row it leaves undefined (refused,
not-ascertained or don't-know codes 7/8/9). These items define the target and are never imputed.
Exclude 2024/2025 respondents who also appear in 2019–2023 (re-interviews or linkage), if §1's open check finds any.
Record the number of rows excluded at each step.

**4.2 Outcome.** `lung_cancer = 1` if `CANEV_A = 1` and `LUNGCAN_A = 1`, else 0 (`data.target_from_codes`). This is
unchanged and still a self-reported lifetime history.

**4.3 Features and preprocessing.** Use the 11 reduced-set fields, mapped by the existing cleaning code with no new
levels. Pass them through the **frozen artifact's own pipeline**: the age median (54) fitted on the training rows, the
fixed one-hot categories and the fixed scaling. Do not refit or re-estimate anything on the new data. Missing
answers become `Unknown` (categorical) or null (age), exactly as in training. Report the missingness of every field
by year next to the training rows. A field more than 10 percentage points more often missing than in training is
reported as a comparability problem, not corrected.

**4.4 Primary and secondary metrics.**
- Primary: **AP** and **ROC-AUC** of `lr_reduced`, per year and pooled, with PSU-cluster bootstrap intervals within
  year (2,000 resamples, seed 42, model fixed).
- Calibration: O/E (exact Poisson interval), calibration intercept and slope, and Brier and scaled Brier.
- Operating point at the frozen threshold 0.009752910401242721: flagged %, recall, precision and specificity
  (Wilson intervals), with the age 50–80 and ever-smoked proxy as comparator.
- Subgroups, with the same estimators as `scripts/experimental_v4.py` and `scripts/subgroup_uncertainty.py`:
  - O/E by the four report age bands;
  - recall at the frozen threshold by income group, with the high-versus-other difference (Newcombe, plus a PSU
    bootstrap);
  - recall among never-smoking cases.
  Groups with fewer than 20 cases are reported as counts only.
- Unweighted results are primary. Survey-weighted versions are a sensitivity analysis and are not population
  estimates (`docs/STATISTICAL_LIMITATIONS_AND_SURVEY_DESIGN.md`). 2024 and 2025 strata are never pooled: estimate
  within each year and combine point estimates by case-weighted averaging.

**4.5 Interpretation criteria (fixed in advance).** Reference values are final_v1's held-out test results:
AP 0.0249 (PSU 0.0175–0.0390) and ROC-AUC 0.867 (PSU 0.840–0.891).
- *Ranking holds* if the pooled ROC-AUC interval overlaps 0.840–0.891 and the pooled AP is above the new prevalence
  with an interval that excludes it.
- *Ranking degraded* if the pooled ROC-AUC upper bound is below 0.840.
- *Calibration holds in the large* if the O/E interval includes 1. Otherwise report the direction. Because the
  prevalence differs (§3.5), O/E ≠ 1 alone is not a failure of ranking.
- *Subgroup findings replicated* if the under-50 O/E interval lies below 1 and the high-income recall difference
  interval lies below 0 in the new data. *Not replicated* if either interval includes 0 (or 1). With about 265 cases,
  "not replicated" can also mean underpowered; say so.
- Nothing in the result changes final_v1. Any recalibration remains the separately labelled secondary analysis of
  §3.5.

**4.6 Must remain untouched.** `models/final_v1/` (artifacts, manifest, threshold), `results/final_v1/` (including
the test lock and test results), the 2019–2023 cohort file and its hashes, every historical `results/*` folder,
and this protocol's §1–§4 text after sign-off. Write new outputs only to `results/temporal_v1/` and
`data/processed/temporal_2024_2025.csv.gz`. Run the evaluation under its own lock file, once.

## Change log

| Date | Change | Reason |
| --- | --- | --- |
| 2026-12-04 | Protocol written | — |
| 2026-12-15 | §4 added: inclusion/exclusion, preprocessing and missing data, metrics incl. income and never-smoker subgroups, interpretation criteria, untouched items | handoff audit; nothing had been applied to 2024–2025 data; requires research-lead sign-off before running |
