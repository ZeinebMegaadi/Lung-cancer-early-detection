# Phase G: final audit

Date: 2026-12-03. Scope: run `final_v1` (package `src/lung_cancer_pipeline`, API, Docker, tests, report). Every
claim below was checked by running something; the evidence file or command is named. Nothing was committed or pushed.

## Summary

| Area | Verdict | Evidence |
| --- | --- | --- |
| Scientific validity | OK, with stated limits | framing, feature sets and claims match the audit decisions; report Sections 2, 7, 11 |
| Data leakage | No leakage found | code assertions + `tests/test_metrics_cv.py::test_outer_fold_uses_no_validation_labels` + test-row guard |
| Reproducibility | OK | fixed seeds; an in-memory refit of the primary model gives predictions identical to the saved artifact; a recomputed CV outer fold (repetition 3, fold 2) matches the saved out-of-fold scores (to 1e-8); one command per step |
| Train/inference parity | OK | one pipeline object; `test_training_inference_parity` (diff ≤ 1e-12); container = local (max diff 2.1e-17) |
| Automated tests | 52 passed, 0 failed, 0 skipped | `results/final_v1/verification/pytest.xml` (live container included) |
| Docker build and runtime | OK | image built; Compose service healthy; `docker_smoke.json`: 11/11 checks |
| API behaviour | OK | valid → 200 + probability in [0,1]; unknown category / bad age / missing / extra / malformed → 422 naming the field |
| Artifact versioning | OK | skops + manifest (version, SHA-256, schema, config, data hash, thresholds, CV summary, versions); tamper and allow-list tests |
| Report accuracy | OK | all numbers are macros generated from saved outputs; `scripts/verify_report_numbers.py`: 14/14 headline numbers recomputed from raw predictions match the PDF |
| Figure inclusion | OK | 12 new + 5 historical + 4 EDA figures included; build copies them and warns on any missing file (none) |
| Documentation consistency | OK after this phase | README, DEMO_GUIDE, methodology, model card, report and app state the same framing and numbers |
| Historical artifacts | Untouched | no file under `results/modelling`, `scripts/modelling.py`, `models/demo_logreg.*`, `report/`, `data/raw`, `data/clean` modified since the session started |

## 1. Scientific validity

- **Target and framing.** Lifetime self-reported history. Every document says it is not early detection, diagnosis or
  future risk. The reduced feature set is never called "pre-diagnosis".
- **Primary model choice.** Pre-specified (parsimony, calibration, interpretability), not chosen by score. XGBoost
  matched but did not beat LR: paired AP difference −0.002, higher in 6/25 folds.
- **Reverse-causation sensitivity.** The full set is higher in 25/25 folds (+0.024 AP). It is reported as an upper
  bound; the report does not claim reverse causation is eliminated.
- **Recent-diagnosis sensitivity.** Recent cases are a subset, never relabelled, and the analysis is labelled
  cross-sectional. Counts were verified from the raw files: 219 / 321 / 30.
- **Survey design.** Weighted metrics are labelled as a sensitivity. The PSU-cluster bootstrap is used on test only.
  There is no claim of design-based validation.
- **Uncertainty.** Fold SD, range and SD of repetition means; no significance tests on dependent folds. Test bootstrap
  intervals are stated to hold the model fixed. The row-bootstrap O/E interval is flagged as too narrow, and the PSU
  interval is given.

## 2. Leakage checks

| Risk | Control | Verified by |
| --- | --- | --- |
| Same person in train and test | re-interviews removed; overlap asserted | `build_cohort`, `test_cohort_counts_and_integrity`, `evaluate_test` assertion |
| Test rows used before freezing | `load_cohort` refuses without `allow_test=True`; only `evaluate_test` passes it | `test_test_rows_need_explicit_permission`; grep shows a single call site |
| Preprocessing fitted on validation rows | all fitted steps inside the Pipeline | `test_age_imputed_with_fit_rows_median_only` |
| Selection or thresholds using outer labels | inner folds partition outer-train; thresholds from inner OOF | assertion in `outer_task`; label-flip test |
| Second look at test | lock file | `evaluate-test` refuses to rerun |
| Rule leakage | screening flags never features | `config.FEATURE_SETS` |

Disclosed: the midterm descriptive inspection of the test rows; the post hoc C-rule change (training-only, before any
final fit); the E3 convergence correction (from earlier work).

## 3. Reproducibility

`build-cohort → cv → train → evaluate-test → figures → docs/report/build.py`. Each step is one command and writes a
log to `results/final_v1/logs/`. Seeds: 42; outer repetitions use 42–46. The CV run config records the cohort SHA-256.
Package versions are recorded in every manifest. No absolute paths in code: the root is derived from the package
location and can be overridden with `LCP_ROOT`.

## 4. Open issues and recommendations (need your decision)

1. **Model artifact: resolved.** `models/final_v1/` (1.2 MB) is now committed on the feature branch through a narrow
   `.gitignore` exception (`models/*` + `!models/final_v1/`); the demo model stays ignored. It was inspected before
   committing: its largest array has 54 elements (coefficients, scaler statistics, imputer median, categories) and the
   XGBoost booster contains only trees. There is no individual-level data and no local path. Teammates can run the
   API without the NHIS data.
2. **Superseded files kept, not deleted.** Candidates for removal, but only with your approval:
   - `scripts/demo_model.py` and `models/demo_logreg.*` (demo model with the duplicate encoder);
   - `legacy/app_demo_v0.py`;
   - `docs/modelling_findings_summary.html` (outdated wording: calls outer folds "held-out data");
   - `CHANGES_PLAN.md` (stale midterm plan);
   - `results/final_v1/cv_superseded_ap_selection/` (27 MB; kept for transparency).
3. **`run_all.py`** still covers only the midterm pipeline. The final pipeline commands are documented separately in
   the README. Kept as is so the midterm pipeline is unchanged.
4. **Subgroup calibration** (sex, race/ethnicity, age band) was not evaluated. Worth adding before any wider use.
5. **Streamlit** is optional and runs locally only; it is not part of the Docker image.
6. **Minor.** One 10 pt overfull box inside a TikZ node, with no effect on page margins. pytest shows one Starlette
   deprecation warning about `httpx`.
7. **Midterm EDA figures** in the report describe the pre-correction population (149,928). They are labelled so in
   their captions.

## Update 2026-12-04 (engineering hardening; the text above is kept as written on 2026-12-03)

Details: [FINAL_ENGINEERING_REPORT.md](FINAL_ENGINEERING_REPORT.md).

- **Tests:** "52 passed, 0 skipped" held only with a running container. Without one, the suite skips the live-container
  test. The suite is now larger: synthetic end-to-end, report verifier, logging and error leakage, version guard.
- **Open issue 4 (subgroup calibration)** is now examined in an exploratory way, on training rows only:
  `results/experimental_v2/`. The age-band pattern is confirmed and stable. A spline for age does not fix it. Sex and
  race/ethnicity O/E near 1 is largely mechanical.
- **Open issue 2 (superseded files):** all kept. `docs/modelling_findings_summary.html` now has a visible "historical"
  banner. `CHANGES_PLAN.md` and `models/demo_logreg.*` exist only locally (excluded / ignored), not in the repository.
- **Reproducibility:** dependencies locked (`uv.lock`). Base image pinned by digest. Cohort rebuilt from raw data with
  identical content. Artifact version guard added. CI added.
- **Report errata found** (report not changed): (a) the 30 undeterminable-timing cases split 10 not ascertained /
  20 top-coded, not 7 / 23 (§3.7, macros `dxUnkNA`/`dxUnkTop` come from a `cohort_summary.json` written by an earlier
  version of the code; total 30 and all models unaffected); (b) §9.3 and §11 attribute the age-band miscalibration to
  linear age and call a non-linear age term "the natural fix". The follow-up does not support that.
