# Final scientific audit of the research report

Date: 2026-12-15. Scope: the midterm report, the previous report edition (2026-12-06, archived in
`docs/report/archive/edition_2026-12-06/`), the report sources and build script, the `final_v1` artifacts, the
rare-event study, the experimental follow-ups, the supporting documents and the website.

**Ground rules kept.** `final_v1` was not refitted and none of its artifacts were overwritten. The held-out test set
was not read for anything new: every new analysis uses training rows only (`test_rows_used: 0`). No threshold,
feature set or model was chosen with test results. No metric was invented: every number in the new report is read
from a saved output by `docs/report/build.py` (`\R{key}` macros in `docs/report/generated/numbers.tex`).

## 1. How the numbers were checked

1. **Independent recomputation.** A separate script recomputed the cohort counts, CV summaries, paired comparisons,
   test metrics, operating points, bootstrap intervals and age-band calibration from the saved predictions and
   CSVs. All values below agreed with the saved artifacts.
2. **`scripts/verify_report_numbers.py`** (recomputes the headline numbers from the saved predictions and checks them
   against the report's number file): **14/14 match**; `test_predictions.csv.gz` and `oof_all.csv.gz` match their
   committed evidence hashes.
3. **Build checks** (`docs/report/build.py`): 0 undefined references or citations, 0 missing number keys, 0 overfull
   boxes above 2 pt.
4. **PDF text check.** Text extracted from the compiled PDF (`pdftotext`) was searched for the headline values and for
   claim wording (early detection, screening, validated, future risk). One wording issue was found and fixed (§3,
   item 14).
5. **Visual inspection.** Every page of the compiled PDF was rendered (`pdftoppm`) and looked at, after each layout
   change. The layout defects found are listed in §3, items 17 and 18.

## 2. Verified values (authoritative sources)

| Quantity | Verified value | Authoritative source |
| --- | --- | --- |
| Eligible cohort | 139,527 adults, 570 cases (0.41%) | `data/processed/cohort_summary.json`; asserted by `lung_cancer_pipeline.data` |
| Training / test | 111,565 / 459 (79.96% of rows); 27,962 / 111 | same; zero participant overlap, no duplicate participants |
| Midterm cleaned file | 149,928 interviews, 619 cases | `data/clean/final_features.csv` |
| 2020 re-interviews | 10,415 in `adultlong20`; 10,401 rows (49 cases) removed, the rest already excluded for an unknown outcome | `src/lung_cancer_pipeline/data.py` (asserts 10,415); cohort builder |
| Diagnosis timing | ≤ 2 y: 219 (179 train / 40 test); > 2 y: 321; undetermined: 30 = 10 age not ascertained + 20 top-coded | regenerated `cohort_summary.json` |
| Feature counts | midterm 38 kept of 67 candidates; E1–E3 37 columns; reduced 11 fields / 39 matrix columns; full 14 / 54 | `results/modelling/`, `models/final_v1/*.json` |
| Majority-class accuracy | 99.59% (train), 99.60% (test) | cohort counts |
| CV, primary (LR reduced) | AP 0.0244 ± 0.0051 (range 0.0162–0.0362), ROC-AUC 0.855, slope 0.986, O/E 0.998; C = 0.1 in all 25 folds | `results/final_v1/cv/summary.csv`, `fold_metrics.csv` |
| CV, LR full / XGBoost reduced | AP 0.0484, ROC-AUC 0.895, slope 1.009 / AP 0.0223, slope 0.81 | same |
| Test, primary | AP 0.0249 (row 0.0187–0.0399; PSU 0.0175–0.0390); ROC-AUC 0.867 (0.840–0.892); slope 1.049 (0.91–1.21); O/E 0.970 | `results/final_v1/test/test_metrics.csv`, `posthoc/test_slope_ci.json` |
| Test, frozen threshold 0.00975 | TP 69, FP 3,399, FN 42, TN 24,452; 3,468 flagged (12.4%); recall 0.622 (0.53–0.71); precision 0.020; specificity 0.878 | `results/final_v1/test/test_operating_points.csv` |
| Test, comparator rule | 21.8% flagged; recall 0.667 (74/111); precision 0.012; specificity 0.784 | same |
| Test, other models | LR full AP 0.0665; XGBoost AP 0.0235; recent subset ROC-AUC 0.848 (40 cases) | `test_metrics.csv` |
| Age-band O/E (training OOF) | 18–49 0.41 (14 cases, 34 expected); 50–64 1.10; 65–74 1.20; 75–85 0.92; stable across repetitions | `results/final_v1/posthoc/age_band_calibration.csv`, `results/experimental_v2/` |
| Rare-event study | no strategy better than unweighted LR in more than 10 of 25 folds; every corrected interval includes 0; regional +0.0012 (−0.0009 to +0.0033; 19/25 folds, 5/5 repetitions) | `results/rare_event_v1/` |
| Probability inflation (1 / O/E) | case weight 5 ≈ 5×; weight 20 ≈ 16×; undersampling 10:1 ≈ 18×; balanced weights or 1:1 oversampling ≈ 71× (O/E 0.014) | `results/rare_event_v1/strategy_summary.csv` |
| Income recall (training OOF) | High 0.43 (0.35–0.52; 122 cases) vs 0.62–0.71; 0.40–0.43 across repetitions | `results/rare_event_v1/subgroups_final_v1.csv`, `results/experimental_v3/income_recall_stability.csv` |
| Permutation importance | age 0.0129, smoking 0.0106, every other input ≤ 0.0018 | `results/rare_event_v1/` |
| Splines (RCS, 5 knots) | log-loss +0.00001; 18–49 O/E 0.52; 65–74 1.06 | `results/experimental_v2/age_spline_*.csv` |

## 3. Inconsistencies and errors found, and their correction

| # | Finding | Incorrect / unclear | Verified / corrected | Affected | Correction |
| --- | --- | --- | --- | --- | --- |
| 1 | Stale cohort summary | undetermined timing split 7 / 23 | 10 / 20 (current rule counts a missing diagnosis age as "not ascertained") | first edition §3; `cohort_summary.json` | file regenerated (descriptive counts only; cohort hash unchanged; old copy kept as `cohort_summary.superseded_2026-12-03.json`); build script now refuses a stale file; erratum in Appendix A |
| 2 | Earlier experiments overstated | "all E1–E3 variants reached AP 0.045–0.051, ROC-AUC 0.89–0.90" | 15 E1 model variants: AP 0.029–0.051, ROC-AUC 0.81–0.90 | previous executive summary | Appendix A, Discussion §10.4 |
| 3 | Probability inflation overgeneralised | "weighting and resampling inflated probabilities about 70-fold" | only balanced weights / 1:1 oversampling (≈ 71×); milder strategies ≈ 5–18× | previous rare-event section | Section 6.3, Discussion, Appendix A |
| 4 | Spline result overclaimed | "linear age is not the (main) cause" | splines did not improve log-loss but moved band ratios partly (18–49 0.41 → 0.52; 65–74 1.20 → 1.06); an age × smoking interaction changed nothing; cause not established | README, `docs/model_card.md`, `docs/DEMO_GUIDE.md`, `docs/methodology.md`, `docs/FINAL_ENGINEERING_REPORT.md`, previous report | wording corrected; dated erratum added to `FINAL_ENGINEERING_REPORT.md` (historical text kept) |
| 5 | Regional result mixed up | "regional features added nothing (0.0476 vs 0.0474)" | that comparison used the 37-column set and is in no saved output; on the reduced set the gain is +0.0012 (interval includes 0) | previous §4 | Section 8.3, Appendix A; listed as not reproducible (§4) |
| 6 | Naming clash | "rf_balanced" read as E1's BalancedRandomForest | it is a random forest with balanced class weights | rare-event tables and figures | readable labels in `scripts/rare_event_study.py` and `build.py` |
| 7 | Unexplained count | 10,415 vs 10,401 re-interviews | 10,415 re-interviewed adults; 10,401 rows removed, the rest already excluded (unknown outcome) | previous §3 | Section 2.3, Appendix A |
| 8 | Feature counts conflated | "38 features" vs "11 inputs" used interchangeably | 38 of 67 (midterm table), 37 (E1–E3), 11 / 39 (reduced), 14 / 54 (full) | report, website | Table 4, Appendix A; the website already carried a note |
| 9 | Website omitted a known limitation | limitations came only from the frozen manifest, which predates the age-band finding | age-band miscalibration and income recall gap now shown as post-freeze limitations (manifest untouched) | `api/main.py`, `web/app.js` | new `limitations_post_freeze`; asserted in `tests/test_platform.py` |
| 10 | E1 variant count | "16 variants + dummy + proxy" | 15 model variants + prior baseline + comparator rule (17 rows) | `docs/FINAL_PRESENTATION_READINESS_AUDIT.md:184` (historical audit) | correct count in Appendix D; the historical audit is left as written |
| 11 | No-skill reference on the test set | test AP compared with 0.0041 (training prevalence) | test prevalence 0.40% | new draft Discussion and Conclusion | corrected before publication |
| 12 | "Pre-registered" threshold | implied formal registration | threshold was frozen before testing; nothing was registered | new draft Conclusion | wording corrected |
| 13 | Midterm odds ratio | 7.7 presented as if recomputed | 7.7 is quoted from the midterm (uncorrected population); training-cohort OR 7.3 (5.8–9.3) is recomputed | Section 4.2 | attribution added |
| 14 | "Validated application" | could be read as clinical validation | "tested application" | Section 1.3 | wording corrected |
| 15 | Equal-recall claim | "better than the rule at equal recall" | test recall 0.622 vs 0.667 at 12.4% vs 21.8% flagged; the advantage is fewer flags for similar recall | new draft Conclusion | wording corrected |
| 16 | Build overwrote the published PDF | `build.py` copied every draft over `project_research_report.pdf` | draft is `main.pdf`; the published PDF is replaced only with `--publish`, after inspection | `docs/report/build.py` | fixed |
| 17 | Figure defects | legend over a data point; fonts too small at page width; log-axis ticks unreadable; multi-panel figures shrunk to illegibility in the appendix | redrawn from saved CSVs (`rare_event_study.py --figures-only`, no fitting); appendix figures shown full width | Figures 5–7, Appendix E | fixed |
| 18 | Table and layout defects | raw operating-point names (`recall_0.60`); overflowing tables; floats placed above their section heading; justified narrow columns | readable names; tables fitted to the text width; float barriers per section; ragged columns | Sections 2–8, appendices | fixed |

Rounding only, not an error: `docs/DEMO_GUIDE.md` gives majority-class accuracy as 99.6% (99.59% train, 99.60% test).

## 4. Results that cannot be reproduced from saved artifacts

These come from earlier notes or reports. They are quoted only as history, with that label, and never as findings.

- About a third of former-smoker cases quit at or after their diagnosis age (Phase A audit notes, n ≈ 121).
- The mean predicted probability (0.23) and O/E (≈ 0.02) of E1's balanced random forest.
- The regional comparison on the 37-column set (AP 0.0476 vs 0.0474).
- The midterm's smoking odds ratio of 7.7 (in the midterm report; the corrected-cohort value 7.3 is recomputed).

## 5. Unresolved

- **Age-band interval, two definitions.** The report gives O/E 0.41 (0.23–0.69) under 50 from repetition-0
  predictions (`posthoc/age_band_calibration.csv`); `experimental_v2`, the README and the model card give 0.41
  (0.22–0.68), the mean over five repetitions. Both are correct for their definition; the expected count differs slightly
  between repetition 0 and the five-repetition mean.
- **Cause of the age-band miscalibration** is not established. It should be studied on new data before any
  recalibration.
- **Temporal validation** on NHIS 2024–2025 (`docs/TEMPORAL_VALIDATION_PROTOCOL.md`) has not been run; four checks on
  the new files remain open.
- **Container check** (`results/final_v1/verification/docker_smoke.json`, 2026-12-04, 11/11) was not repeated in this
  audit; Docker was not run.

## 6. New experimental outputs (kept separate)

`results/experimental_v3/` (`scripts/experimental_v3.py`, training rows only, 2026-12-14 23:49 UTC, 67 s). Harness
checks: the linear specification reproduces final_v1's saved OOF predictions to 4.8e-9; the regional specification
reproduces the rare-event study's fold APs exactly. Findings: an age × ever-smoking interaction does not explain the
age-band pattern; survey year, region and region × year add less than the regional variables and nothing
distinguishable; Nadeau–Bengio intervals for final_v1's own paired comparisons (full − reduced +0.0240,
0.0168–0.0312; XGBoost − LR −0.0021, −0.0080 to +0.0039); the high-income recall gap is stable; corrected-cohort odds
ratios. **Nothing was adopted;** none of these results justified changing the frozen model.

## 7. Verification summary

| Check | Result |
| --- | --- |
| Test suite (`results/final_report_audit/pytest.xml`) | 94 passed, 0 failed, 1 skipped (live-container test needing `LCP_API_URL`) |
| Report numbers vs saved outputs | 14/14 match; evidence hashes match |
| LaTeX build | 44 pages; 0 undefined references/citations; 0 missing keys; 0 overfull boxes > 2 pt |
| PDF inspection | every page rendered and inspected; defects in §3 items 17–18 fixed and re-inspected |
| `final_v1` artifacts | unchanged; test set not re-evaluated |
