# Final research-quality audit and cross-project correction (2026-12-15)

Scope: the research-quality brief of 2026-12-15, which followed the final scientific audit
([FINAL_REPORT_AUDIT.md](FINAL_REPORT_AUDIT.md)). **final_v1 was not refitted. Its artifacts, threshold and
held-out evaluation were not changed or repeated, and no new analysis read a test row.** Every new number comes from
training rows only, with final_v1's 25 grouped outer folds, or from saved training out-of-fold (OOF) predictions.
Nothing was committed, pushed or deployed.

## 1. Problems found

| # | Problem | Where | Status |
| --- | --- | --- | --- |
| 1 | Regional gain called "narrowly passing the selection policy"; the policy was set post hoc and the corrected interval includes 0 | FINAL_IMPLEMENTATION_AUDIT §5 | corrected with a dated note |
| 2 | "They added nothing measurable" (regional variables) | README | corrected: +0.0012 AP, 95% −0.0009 to +0.0033, not adopted |
| 3 | "The gain is small but consistent" (regional) without the interval in the same sentence | RARE_EVENT_REPORT §7 | reworded; the interval follows |
| 4 | Age-band miscalibration analysed on fixed cut points only; no curves by band; no check of other models | report §7.2 | added (§3 below) |
| 5 | Income gap reported without TP/FN, specificity, fold-level stability, a CI for the difference, threshold sensitivity or strata | report §8.5, model card | added (§3 below) |
| 6 | Never-smoking cases are almost never flagged; not stated anywhere | all documents | added to report, model card, README, demo guide, website |
| 7 | Permutation importance reported on repetition-0 folds only, without rank stability | report §8.4 | 25-fold stability added |
| 8 | E1–E3 history not comparable at a glance with later experiments; no single table of all experiments | report App. D | master experiment table from the registry |
| 9 | Numbers repeated by hand across report, README, model card, website; no machine-readable record | project-wide | results registry with consistency tests (§4) |
| 10 | Website post-freeze limitations typed by hand in `api/main.py` | API | now worded from registry values |
| 11 | Report did not say why maximising recall alone is invalid, or what the survey weights do and do not support | report §5.5, §5.6 | one sentence each added |

Values the brief asked to verify, all confirmed against saved outputs: O/E 0.41 at 18–49 and 1.20 at 65–74
(`results/experimental_v2/`, `results/experimental_v4/`); 5-knot spline 0.52 at 18–49, log-loss +0.00001
(`age_spline_summary.csv`); age × smoking O/E 0.41, log-loss +0.00004 (`results/experimental_v3/spec_summary.csv`);
E1 AP **0.029–0.051** and ROC-AUC 0.809–0.899 across **15** model variants (17 rows with the prior-only baseline and
the comparator rule; `results/modelling/model_comparison.csv`).

## 2. Comparability of the experiments

All experiments used the same 111,565 training rows (459 cases), confirmed from `experiment_config.json`,
`run.json` files and the manifest. E1–E3 used the 37-column development set (includes COPD, self-rated health, BMI,
current/former smoking and the three regional variables) and one 5-fold split with seed 42, which equals final_v1's
first repetition. Their AP is therefore comparable with final_v1's **full-set** CV (0.0484), not with the approved
reduced model (0.0244). Every later experiment used the reduced set and all 25 folds and is directly comparable with
final_v1. E1–E3 recorded no calibration. The master table is
[results/registry/experiment_master_table.md](../results/registry/experiment_master_table.md) and report Table 25.

## 3. Additional analyses (`scripts/experimental_v4.py`, [results/experimental_v4/](../results/experimental_v4/README.md))

Exploratory and post hoc; harness check: the unchanged specification reproduces final_v1's saved OOF predictions to
4.8e-9; `test_rows_used: 0`; wall time 94 s.

**Age bands.**

| Age (report bands) | Adults | Cases | Expected | O/E (95%) | Range over 5 repetitions |
| --- | ---: | ---: | ---: | --- | --- |
| 18–49 | 48,662 | 14 | 34.5 | 0.41 (0.22–0.68) | 0.40–0.41 |
| 50–64 | 28,379 | 99 | 90.7 | 1.09 (0.89–1.33) | 1.08–1.10 |
| 65–74 | 19,488 | 159 | 132.9 | 1.20 (1.02–1.40) | 1.19–1.20 |
| 75–85 | 14,762 | 186 | 201.6 | 0.92 (0.79–1.07) | 0.92–0.92 |

- Five band schemes (report, ten-year, screening-oriented, shifted ±5 years): the youngest band is over-predicted in
  every scheme (interval below 1 in 4 of 5; the exception is ten-year 18–29 with 2 cases), the sixties
  under-predicted (60–69: 1.29, 1.08–1.52), 80–85 over-predicted (0.82, 0.67–0.99).
- Saved CV models: under-50 O/E 0.41 (age only), 0.39 (full LR), **0.97 (XGBoost)**; XGBoost's global slope is 0.81.
- Calibration experiment (one question, stated before running: does a separate level per age band remove the band
  miscalibration without worsening OOF log-loss?): ten-year indicators bring 18–49 to 0.86 on the report bands (not
  the bands they were given); log-loss −0.00005 (−0.00020 to +0.00011), AP +0.0000, slope 0.96. Report-band
  indicators give 0.84, near 1 partly by construction. **Not adopted**: no OOF improvement, post hoc, and fixing one
  band is no reason to change a frozen model.
- Conclusion used in every document: overall calibration is not subgroup calibration; the miscalibration remains;
  splines did not improve log-loss; age × smoking did not explain it; more flexible age terms reduce it without
  improving fit; the cause is not established.

**Income** (frozen threshold, training OOF repetition 0, Wilson 95%):

| Income | Adults | Cases | Prev. % | TP/FN | Recall (95%) | Precision | Specificity | Flagged % | ROC-AUC | Recall over reps | Fold IQR |
| --- | ---: | ---: | ---: | --- | --- | ---: | ---: | ---: | ---: | --- | --- |
| Below poverty | 11,420 | 73 | 0.64 | 45/28 | 0.62 (0.50–0.72) | 0.019 | 0.794 | 20.8 | 0.80 | 0.62–0.66 | 0.54–0.71 |
| Low | 19,608 | 119 | 0.61 | 84/35 | 0.71 (0.62–0.78) | 0.022 | 0.809 | 19.4 | 0.83 | 0.70–0.71 | 0.64–0.76 |
| Middle | 32,896 | 145 | 0.44 | 93/52 | 0.64 (0.56–0.71) | 0.021 | 0.865 | 13.7 | 0.87 | 0.64–0.66 | 0.60–0.69 |
| High | 47,641 | 122 | 0.26 | 53/69 | 0.43 (0.35–0.52) | 0.018 | 0.940 | 6.1 | 0.85 | 0.40–0.43 | 0.33–0.48 |

- High vs the other groups combined: 0.43 vs 0.66, difference −0.22 (Newcombe 95% −0.32 to −0.12); lower in 24 of
  25 folds (about 24 high-income cases per fold) and all 5 repetitions. **Stable; not sample-size driven.**
  *Corrected in `docs/FINAL_HANDOFF_AUDIT.md` §2.1: the repetitions re-use the same cases. Not tied to one split,
  but the sample-size uncertainty is the interval; see `results/subgroup_uncertainty_v1/`.*
- **Not a calibration problem**: O/E 1.01 (near 1 by construction, income is an input). Within-group ranking is
  similar (ROC-AUC 0.85).
- **Threshold-related, not threshold-specific**: high-income adults receive lower risks (median for cases 0.0082 vs
  0.0132–0.0156), matching their lower prevalence and fewer ever-smoking cases (71% vs 82–83%), so one threshold
  flags 6.1% of them vs 13.7–20.8%. The ordering holds at every threshold from 0.005 to 0.02.
- **Feature distributions explain part of it**: among ever-smokers recall is 0.61 vs 0.70–0.85; among adults 65+
  0.52 vs 0.76–0.79. No causal or fairness claim is made.
- Never-smokers: 2 of 83 never-smoking cases flagged.
- Race/ethnicity: only White (376) and Black (39, low reliability) reach 20 cases; Hispanic 18, Asian 12, AIAN 8,
  AIAN and other 5, Other or multiple 1: no inference. All subgroup estimates are unweighted and ignore the design.

**Permutation importance** (all 25 folds): age ranks 1st and smoking 2nd in every fold; they are the only inputs
whose corrected 95% interval for the AP drop excludes zero. Predictive reliance, not causation.

## 4. Results registry

`scripts/build_results_registry.py` → `results/registry/verified_results.json` (398 values from 30 source files,
each with selector, description and the source's SHA-256) and `experiment_master_table.{csv,md}` (10 experiments).
It reads saved outputs only and writes only `results/registry/`; no historical output is modified. NaN values (for
example precision when nothing is flagged) are stored as `null`.

Consumers and checks:
- `docs/report/build.py` emits `\R{reg-...}` macros and the master, income and band-boundary tables from it, and
  asserts that 9 overlapping values (cohort counts, threshold, test AP and ROC-AUC, CV AP, E1 feature count) agree
  with what the build reads directly.
- `api/main.py`: `/api/results` serves the registry; the website's post-freeze limitations are formatted from
  registry values; the performance page shows the experiment history table.
- `tests/test_results_registry.py` (30 tests): source hashes unchanged since the build; a fresh read reproduces every
  value and the master table; every value names a registered source; registry agrees with the manifest
  (threshold, version, hash, rows) and E1 counts; every exploratory `run.json` has `test_rows_used: 0`; report
  numbers agree; API limitations quote registry values; and a denylist of six corrected statements (0.045–0.051,
  "16 variants", "caused by the linear age", "narrowly passing the selection policy", "added nothing measurable",
  "spline(s) did not change") is absent from the current documents (README, model card, demo, platform,
  methodology, rare-event report, reproducibility, implementation audit, API, website, report sections; the
  corrections appendix quotes them on purpose and is excluded).

## 5. Review of the other findings (§5 of the brief)

- **A. Class imbalance.** Prevalence 0.41%; no-skill AP 0.0041; majority-class accuracy 99.59%. Strategy APs
  0.0211–0.0244, none better than unweighted LR (all corrected intervals include 0); balanced weighting / 1:1
  oversampling O/E 0.014 (about 71-fold inflation), milder strategies 5–18-fold; at matched training recall they flag
  12.6–13.1% vs 12.5% with precision 0.019–0.020. The report's conclusion is dataset-specific ("they do not show that
  weighting or resampling never helps"), confirmed unchanged.
- **B. Threshold.** 0.00975 = highest threshold with training OOF recall ≥ 0.60 (the comparator rule's training
  recall), frozen before testing. Training OOF at that threshold: recall 0.60, precision 0.020, 12.3% flagged; at 0.5
  nobody is flagged (no predicted probability reaches 0.5). Added: recall alone is not a valid objective because
  flagging everyone gives recall 1.
- **C. Feature sets.** Midterm table 38 columns (of 67 candidates); E1–E3 37; reduced 11 fields / 39 columns
  (approved); full 14 / 54; reduced + regional 14 fields. Full minus reduced AP +0.024 (0.017–0.031), the one clear
  gain, but from answers that can follow a diagnosis; described as an upper bound, not future prediction.
- **D. Regional.** +0.0012 AP (corrected 95% −0.0009 to +0.0033); higher in 19/25 folds and 5/5 repetition means;
  log-loss −0.00004 (−0.00013 to +0.00006); decisions at recall 0.60 unchanged. Same protocol as final_v1. Not
  adopted; a temporal set of about 265 cases could not resolve it either. NHIS 2024–2025 remains planned work.
- **E. Permutation importance.** See §3; not causal.
- **F. Survey weights.** Primary analysis unweighted; weighted metrics are a sensitivity whose variance ignores
  strata and clustering; the PSU bootstrap is used only on the test set; no estimate is a full design-based
  population estimate. Now stated in report §5.6.

No further model experiment was run: the brief allowed only experiments with a clear question, and the remaining
open question (cause of the age pattern) cannot be answered by refitting on the same rows.

## 6. Report changes (edition revised 2026-12-15; 48 pages)

Archived first: `docs/report/archive/edition_2026-12-15/` (published PDF of the first 2026-12-15 edition,
byte-identical, plus its sources). Changes: §5.5 recall-alone sentence; §5.6 survey-weights paragraph; §7.2
age-band persistence (repetitions, boundaries, other models), Figure 7 (calibration by age band), age-band indicator
experiment, rewritten conclusion; §8.4 25-fold importance stability; §8.5 Table 22 (income) and rewritten income,
never-smoker bullets; §10.4 E1 range from registry; §10.5 "Subgroup differences" (replaces "Fairness"); §11
limitations; §12 conclusion sentence; App. A items 2, 3, 5; App. D master experiment table (Table 25); App. E band
boundary table (Table 29); App. H model card; App. J commands. Build: 48 pages, 0 undefined references or citations,
0 missing number keys, 0 overfull boxes > 2 pt. All 48 pages were rendered and inspected (contact sheets at 60 dpi,
changed pages at 90 dpi); the cramped first version of the master table was redesigned before publishing. The
inspected `main.pdf` was then copied to `project_research_report.pdf` (byte-identical).

## 7. Website and documentation changes

- `api/main.py`: `post_freeze_limitations()` from the registry (age bands for every boundary; income gap with
  interval and fold count; never-smokers; small race/ethnicity groups); new `GET /api/results`.
- `web/app.js`: "Experiment history" table on the performance page from `/api/results`.
- `.dockerignore`: `results/registry/` included so the container serves it.
- README, model card, DEMO_GUIDE, methodology (follow-up log), RARE_EVENT_REPORT (regional wording, importance
  stability), FINAL_IMPLEMENTATION_AUDIT (dated correction).

## 8. Verification

| Check | Result |
| --- | --- |
| Test suite (`results/final_research_quality_audit/pytest.xml`) | 126 passed, 0 failed, 1 skipped (live-container test needing `LCP_API_URL`) |
| `scripts/verify_report_numbers.py` | 14/14 match; evidence hashes match |
| final_v1 artifact SHA-256 vs manifests | lr_reduced, lr_full, xgb_reduced: all match |
| Test-set protection | `load_cohort('test')` raises `PermissionError`; `evaluate-test` lock (`test_run.json`, 2026-12-03) present; no file in `models/`, `results/final_v1/`, `results/modelling/`, `results/rare_event_v1/`, `experimental_v2/v3` changed in this session |
| Model loading | API tests load final_v1 and score (pass) |
| Registry consistency | 30/30 tests pass; build cross-checks pass |
| Website | `node --check web/app.js` passes; `/api/project` and `/api/results` tested through the API client |
| Docker | **not run**: the Docker daemon was not available. `scripts/docker_smoke.py` was deliberately not run because it rewrites a final_v1 evidence file |

## 9. Unresolved items

1. Cause of the age-band miscalibration: not established; needs new data, not more fitting on the same rows.
2. Whether the income gap reflects the model, diagnosis, survival or reporting: cannot be resolved in an
   unweighted, cross-sectional lifetime-history outcome.
3. Design-based (strata/PSU) variance for CV and subgroup estimates: not done.
4. Docker image not rebuilt or smoke-tested in this session.
5. ~~The 17 bibliography entries added in the previous audit were not verified online.~~ Resolved 2026-12-15:
   11 DOIs checked against Crossref, the rest against the publisher/agency page; 16 correct as written, `uscs`
   corrected (now names the U.S. Cancer Statistics Data Visualizations Tool, DHHS/CDC/NCI). Details:
   `docs/REFERENCE_VERIFICATION_AUDIT.md`.
6. Temporal validation on NHIS 2024–2025: protocol only.

## 10. Recommendations

- Run the pre-specified temporal validation (`docs/TEMPORAL_VALIDATION_PROTOCOL.md`) and include age-band and
  income-group calibration and recall as pre-registered secondary outcomes.
- If a future model version is considered, compare flexible age representations on the new data under a
  pre-stated log-loss criterion; do not recalibrate on the training rows.
- Rebuild the registry (`python scripts/build_results_registry.py`) after any new saved output and keep
  `tests/test_results_registry.py` in CI.
- Rebuild the Docker image and run the smoke test only when a fresh evidence file is intended.
