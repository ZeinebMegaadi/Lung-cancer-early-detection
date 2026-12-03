# Final research, ML-evaluation and presentation-readiness audit

**Date:** 2026-12-03 · **Branch:** `feature/final-ml-pipeline-docker` @ `3411f5a` (pushed; not merged to `main`)
**Scope:** whole repository, run `final_v1`, historical E1–E3, report source + compiled PDF, API, Docker, tests, docs.
**Mode:** read-only. No source, artifact, prediction, threshold, report or README was modified. `evaluate-test` was
**not** run. All recomputation scripts ran from a scratch folder outside the repository.

### How the verification was done

| Check | Method | Result |
| --- | --- | --- |
| Cohort | `data.build_cohort(write=False)` rebuilt in memory from the raw NHIS zips and compared row by row with `data/processed/cohort.csv.gz` | identical ids, order, labels and split |
| Folds | `results/modelling/oof_predictions.csv.gz` (E1) merged with `results/final_v1/cv/oof_all.csv.gz` on `person_id` | 111,565/111,565 matched; fold of every row identical (repetition 0 = E1–E3 folds) |
| Final-selection folds | `oof_final.csv.gz` fold column vs CV repetition 0 | identical |
| Artifacts → test predictions | loaded the three `.skops` artifacts (hash-checked) and re-scored the test rows; compared with `test_predictions.csv.gz` | max abs difference 3.0e-9 (LR reduced), 5.0e-9 (LR full), 2.8e-9 (XGB). SHA-256 of the files = `test_run.json` = manifests |
| Metrics | independent code: scikit-learn AP/ROC/confusion, **own scipy MLE** for calibration intercept/slope, own bootstrap, own DeLong | all headline values reproduced (Section C) |
| Thresholds | recomputed "highest threshold with OOF recall ≥ 0.60" from `oof_final.csv.gz` | 0.0097529 / 0.0118914 / 0.0097181 = frozen values |
| Tests | `pytest` (no container URL) | 51 passed, 1 skipped (live-container test) |
| Docker | ran the existing image `lung-cancer-research-api:1.0.0` on port 8765 with `models/final_v1` mounted read-only | `/health` reports SHA `8aa1ec78…`; `examples/request.json` → p = 0.0073567 (= docker_smoke.json); invalid request → 422 naming age, sex, missing diabetes; list body → 422 |
| PDF | rendered all 44 pages and inspected them; read `main.log` | see Section E (Low) and F |

---

## A. Executive verdict

**Ready to present with important caveats.**

The core of the project is sound and I could not break it. The cohort, folds, artifacts, predictions, thresholds and
every headline metric reproduce independently from raw files and saved predictions. I found no train/test leakage,
no fold leakage, no test-driven modification and no early-detection claim in any current document, API text or app.
The framing (cross-sectional identification of adults *reporting* a lifetime lung-cancer history) is maintained
consistently, and the limitations are disclosed more honestly than in most student or even published work.

It is not "ready without caveats" because of four things a careful professor can find:

1. **Calibration is good overall but not within age bands** (my training-only check): the single linear age term
   over-predicts in adults 18–49 (O/E 0.41) and under-predicts at 65–74 (O/E 1.20). The documents say "good
   calibration" without this qualification, and subgroup calibration was never evaluated.
2. **The test calibration slope (1.05) is reported without uncertainty**; with 111 cases its bootstrap interval is
   roughly 0.92–1.21.
3. **The pre-specification and test-once story rests on self-attested evidence**: everything (plan, code, CV, final
   models, test results, report) arrived in one commit made after the test evaluation. File timestamps and hashes are
   consistent, but there is no externally verifiable record that the design was frozen first.
4. **The recent-diagnosis sensitivity is slightly over-interpreted** ("lift does not fall" holds in CV, not on test,
   and AP lift is not prevalence-invariant).

None of these invalidates a result. All four can be fixed by wording, disclosure, and one small extra analysis on
training data; none requires retraining or touching the test set again.

---

## B. Scientific validity

| Component | Assessment |
| --- | --- |
| **Target** | Correctly implemented: `CANEV_A==1 & LUNGCAN_A==1` → 1; `CANEV_A==2` or (`CANEV_A==1 & LUNGCAN_A==2`) → 0; 7/8/9 removed (`data.target_from_codes`, asserted equal to the clean file). It is a lifetime, self-reported, prevalent-survivor outcome, and every current document says so. Valid for the stated cross-sectional question, invalid for any incidence/early-detection question, and the project does not make that claim. |
| **Cohort** | 139,527 / 570 (train 111,565 / 459; test 27,962 / 111) reproduced from raw files. 10,415 2020 re-interviews identified (`adultlong20`), 10,401 removed after target exclusion; participant unique; zero train/test participant overlap; 2020 rows = 21,112. Unlinkable repeat sampling across other years remains possible (disclosed; expected rare). |
| **Features** | Primary "reduced" = 11 raw inputs → 39 one-hot/age columns; "full" = 14 inputs → 54 columns. No target-direct variable, no screening-rule flag, no regional aggregate in any final model. Unknown answers are an explicit category in training and inference (fixes old audit M7). The reduced set is correctly called *less* reverse-causation-prone, never "pre-diagnosis". |
| **Leakage prevention** | Verified in code and by recomputation: all fitted steps inside one `Pipeline`; inner folds partition outer-train only (asserted); thresholds from inner OOF only; test rows only reachable via `allow_test=True` in one call site; lock file prevents a second test run. |
| **Validation** | Repeated nested grouped CV (5×5, inner 3) correctly implemented. Mean fold metrics are the headline; dependence of the 25 folds is stated and no significance tests are run. Internal validation only. |
| **Model selection** | LR primary chosen for parsimony/calibration/interpretability; XGBoost no better (paired ΔAP −0.002, 6/25 folds higher) and over-confident (CV slope 0.81). The C-rule change (AP → log-loss) is coherent, disclosed, and timestamp-consistent with "before final fit and test". Defensible. |
| **Conclusions** | Mostly appropriately limited. Two overstatements: "good calibration" (needs "overall / on the sample scale; not checked by subgroup; mis-fit by age band") and the recent-diagnosis reading (see E-M3). |

### Specific scientific questions

1. **Survivor bias — yes, structural.** Cases are people alive and interviewable a median 3 years after diagnosis
   (501 with an exact interval; 138 ≤ 1 y; 332 ≤ 5 y). Lung cancer kills most patients quickly, so the case group is
   enriched for early-stage, treated, healthier survivors. *Effect on interpretation:* the model describes the profile
   of survivors, and associations with income, education and race may reflect access to diagnosis and survival
   rather than risk. Performance on an incident population is unknown and could be higher or lower.
2. **Post-diagnosis measurement — yes, for every feature.** All answers are given at interview. Even in the reduced
   set, hypertension, heart disease, diabetes and e-cigarette use are "ever told/ever used" answers that can postdate
   the diagnosis or be found during cancer care. *Effect:* coefficients are not pre-diagnosis risk factors.
3. **Reverse causation — still plausible in the reduced set,** smaller than in the full set. Quitting after diagnosis
   (33% of dated former-smoker cases quit at/after diagnosis) is removed by collapsing to ever-smoking; comorbidity
   detection during work-up is not. *Effect:* the reduced-set AP is itself not a clean "pre-diagnosis" estimate; the
   full-set AP is an upper bound containing an unknown mix of genuine risk (COPD is a real risk factor) and consequence.
4. **Surviving vs preceding characteristics — yes, the model cannot distinguish them.** The recent-diagnosis analysis
   only shows that recognisability does not depend *mainly* on long survival; it does not show the features precede
   cancer (recent cases are also measured after diagnosis, and closer to the work-up).
5. **Age at interview — real interpretability problem.** Age at interview = age at diagnosis + survival time. It is the
   strongest feature (coefficient 1.11 per SD; age alone ROC-AUC 0.79), so the model partly learns "old enough to have
   had, and survived, a cancer". Lifetime prevalence rises mechanically with age because history accumulates. Also, a
   single linear age term mis-fits the age gradient (Section D, age-band calibration).
6. **Self-report and misclassification.** Non-differential misclassification of the outcome generally attenuates
   discrimination; metastases from another primary reported as "lung cancer" and recall errors add noise. 209 of 570
   cases (37%) report more than one cancer. *Effect:* estimates are for "reported lung-cancer history", which is the
   stated target, so this narrows the claim rather than invalidating it.
7. **Multiple cancer histories.** 37% of cases have ≥ 2 cancers; their features (treatment effects, surveillance) may
   reflect other cancers. The non-cases include people with other cancers, so the contrast is "lung cancer vs everyone
   else", not "lung cancer vs cancer-free". Not analysed as a sensitivity; worth one sentence.
8. **Association / classification / prediction / causation** are well separated in the report (Section 10 keybox,
   "Associations, not causal effects" on the coefficient table and in the app). "Prediction" is used only in the
   sense of a model output; the report explicitly rejects prospective prediction (Table 1). Good.
9. **Generalisation** is correctly limited to NHIS 2019–2023, internal validation, unweighted sample scale.

---

## C. Metric verification table

All "recomputed" values are mine, from saved predictions/labels, with independent code. "✓" = matches to reported
precision.

### Cross-validation (training rows, 25 folds; prevalence = no-skill AP = 459/111,565 = **0.00411**)

| Metric | Reported | Recomputed | Correct? | Interpretation | Notes |
| --- | --- | --- | --- | --- | --- |
| Primary LR AP (fold mean ± SD) | 0.0244 ± 0.0051 | 0.0244 ± 0.0051 (range 0.0162–0.0362) | ✓ | 5.9× chance; weak but real ranking | fold SD is between-fold spread, not a CI |
| Primary pooled OOF AP per repetition | not headline | 0.0214–0.0242 (mean 0.022) | n/a | pooled ≈ fold mean −0.002; pooling valid here (same C every fold) | both are fine; fold mean is the stated primary |
| Primary ROC-AUC | 0.855 ± 0.017 | 0.855 ± 0.017; pooled per rep 0.853–0.856 | ✓ | | |
| Primary calibration slope | 0.986 ± 0.104 ("0.99") | 0.986 ± 0.104; pooled rep-0 0.978 | ✓ | ≈ 1 overall | not by subgroup (see D) |
| Primary O/E / intercept | 0.998 / −0.002 | 0.998 / pooled 0.0008 | ✓ | | |
| Primary scaled Brier | 0.0098 | pooled 0.0099 | ✓ | ~1% better than predicting prevalence | expected with rare outcome |
| Full LR AP / ROC / slope | 0.0484 ± 0.0071 / 0.895 / 1.009 | 0.0484 ± 0.0071 / 0.895 / 1.009 | ✓ | upper bound | |
| XGB reduced AP / ROC / slope | 0.0223 / 0.851 / 0.809 | 0.0223 / 0.851 / 0.809 | ✓ | over-confident | "0.81" in the brief is CV; test slope is 0.895 |
| XGB full AP / ROC / slope | 0.0516 / 0.895 / 0.863 | 0.0516 / 0.895 / 0.863 | ✓ | | |
| Age only AP / ROC | 0.0116 / 0.793 | 0.0116 / 0.793 | ✓ | | |
| Age + ever-smoking AP / ROC | 0.0187 / 0.846 | 0.0187 / 0.846 | ✓ | | |
| Recent cohort: primary AP / ROC | 0.0164 / 0.840 | 0.0164 / 0.840 | ✓ | no-skill = 179/111,285 = 0.00161 | |
| Recent cohort: full / age+smk ROC | 0.900 / 0.824 | 0.900 / 0.824 | ✓ | | |
| C chosen (primary) | 0.1 in every fold; final 0.1 | 25/25 folds C=0.1; final 0.1 | ✓ | | |
| CV recall-0.60 operating point | recall 0.608, flagged 12.5%, precision 0.020 | from `operating_points.csv` (code path verified, not recomputed from scratch) | ✓ (source) | | |

### Held-out test (27,962 adults, 111 cases; no-skill AP = **0.00397**)

| Metric | Reported | Recomputed | Correct? | Interpretation | Notes |
| --- | --- | --- | --- | --- | --- |
| Primary AP | 0.0249 | 0.0249 | ✓ | 6.3× chance | |
| AP row-bootstrap 95% | 0.0187–0.0399 | own bootstrap 0.0182–0.0388 | ✓ (consistent) | test-sample variability only | model held fixed; excludes fitting/selection variance |
| AP PSU-bootstrap 95% | 0.0175–0.0390 | not recomputed | NOT VERIFIED (code reviewed) | | |
| Primary ROC-AUC (95%) | 0.867 (0.840–0.892) | 0.867; DeLong 0.841–0.893; own bootstrap 0.838–0.892 | ✓ | | |
| O/E (row 95%) | 0.970 (0.95–0.99) | 0.970 | ✓ | row CI too narrow (stated); PSU 0.809–1.144 | |
| Calibration intercept | −0.031 | −0.031 (scipy MLE) | ✓ | ≈ 0 | |
| Calibration slope | 1.049 | 1.0495; **own bootstrap 95% 0.92–1.21** | ✓ value; **CI missing** | consistent with 1, not proof of it | add the interval |
| Brier / scaled Brier | 0.00391 / 0.0113 | 0.00391 / 0.0113 | ✓ | | |
| Mean predicted vs observed | — | 0.0041 vs 0.0040 | — | | |
| Weighted AP / ROC (primary) | 0.0244 / 0.889 | 0.0244 / 0.889 | ✓ | sensitivity, not design-based | |
| Full LR AP / ROC / slope | 0.0665 / 0.894 / 1.030 | 0.0665 / 0.894 / 1.030 | ✓ | | |
| XGB AP / ROC / slope | 0.0235 / 0.864 / 0.895 | 0.0235 / 0.864 / 0.895 | ✓ | | |
| Threshold (frozen) | 0.00975 | 0.0097529 (recomputed from OOF) | ✓ | | |
| Confusion (TP/FP/FN/TN) | 69 / 3,399 / 42 / 24,452 | 69 / 3,399 / 42 / 24,452 | ✓ | | same 27,962 denominator |
| Flag rate | 12.4% (3,468) | 12.40% | ✓ | | |
| Recall (95%) | 0.622 (0.53–0.71) | 0.6216 | ✓ | | |
| Precision | 0.020 | 0.0199; Wilson 95% 0.016–0.025 | ✓ | 2 in 100 flagged report a history; 5× base rate | precision CI not reported |
| Specificity / F1 | 0.878 / 0.039 | 0.8780 / 0.0386 | ✓ | | |
| Proxy TP/FP/FN/TN | 74 / 6,024 / 37 / 21,827 | same | ✓ | | |
| Proxy flag / recall / precision | 21.8% / 0.667 / 0.012 | 21.81% / 0.6667 / 0.0121 (Wilson 0.010–0.015) | ✓ | | |
| Matched workload (primary) | 21.8%, recall 0.793, 88/5,994/23 | same | ✓ | | paired vs proxy: 88 vs 74 cases found, discordant 22 vs 8, exact McNemar p = 0.016 (my post hoc calculation; not in report) |
| Recent subset n / cases | 27,891 / 40 | 27,851 non-cases + 40 le2 | ✓ | older (66) and unknown (5) excluded, not relabelled | |
| Recent AP / ROC | 0.0080 / 0.848 | 0.0080 / 0.848 | ✓ | lift 5.6× (vs 6.3× all-cases) | see E-M3 |
| Recent O/E | 0.353 | 0.353 | ✓ | expected (model predicts lifetime history) | |
| Diagnosis groups | 219 / 321 / 30 | 219 / 321 / 30 (train 179/255/25, test 40/66/5) | ✓ | | |
| Weighted prevalence | ≈ 0.31% | 0.309% | ✓ | | |

No conflicting values were found between report, README, model card, DEMO_GUIDE, app, and saved outputs.

**Why AP, not accuracy.** Always-"no" is right for 27,851/27,962 = 99.6% of test adults and finds nobody. AP averages
precision over recall levels and is anchored at prevalence, so it measures what matters for a rare class.

**Why ROC-AUC 0.87 coexists with 2% precision.** ROC uses the false-positive *rate*: 3,399 false alarms / 27,851
non-cases = 12%, which looks small. Precision uses the same 3,399 false alarms against 69 true positives. With a 0.4%
outcome, even a good ranking produces ~50 false alarms per case found.

**What 2% precision and 62% recall mean.** Flag 12.4% of adults and you capture 62% of people *who already report a
lung-cancer history*; 98 of every 100 flagged adults do not. Nothing about this is clinical: the "cases found" are
known survivors, not undiagnosed cancers, so recall here is not sensitivity of a screening test and there is no
clinical benefit to compute.

---

## D. Model evaluation assessment

| | Primary LR (reduced) | LR full (sensitivity) | XGBoost reduced (sensitivity) | Age/ever-smoking proxy |
| --- | --- | --- | --- | --- |
| Design | nested 5×5 grouped CV; C by inner log-loss; thresholds on inner OOF; final fit + once-only test | same | same, untuned E1 default | fixed rule, same folds |
| Ranking | CV AP 0.024, ROC 0.855; test 0.025 / 0.867 | CV 0.048 / 0.895; test 0.067 / 0.894 | CV 0.022 / 0.851; test 0.024 / 0.864 | binary; not comparable by AP |
| Calibration | overall slope 0.99 CV, 1.05 test; **age-band O/E 0.41–1.20** | slope 1.01 / 1.03 | slope 0.81 / 0.90 (too extreme) | n/a |
| Classification (test, recall-0.60 thr.) | 12.4% flagged, recall 0.62, precision 0.020 | 7.4%, 0.63, 0.034 | 13.5%, 0.64, 0.019 | 21.8%, 0.67, 0.012 |
| Variability | fold AP CV% 21; range 0.016–0.036 | range 0.031–0.064 | range 0.016–0.035 | recall SD 0.055 |
| Strengths | simple, calibrated overall, interpretable, honest about scope | shows how much rests on possibly post-diagnosis features | checks non-linearity / interactions | transparent clinical-style anchor |
| Weaknesses | linear age; no subgroup calibration; modest signal | contaminated by reverse causation | over-confident; no gain | not real USPSTF eligibility |
| Evaluation sufficient? | for a teaching/research presentation, yes, after the calibration caveat | yes as sensitivity | yes as sensitivity | yes |

**Historical E1–E3.** I re-read E1 (16 variants + dummy + proxy), E2 (nested random search, 20 configs × 3
families) and E3 (threshold rules) from `results/modelling/`. Report Tables 3–5 match the CSVs (e.g. E1 BRF
0.0513 ± 0.0181, LR 0.0476 ± 0.0114; E2 XGB 0.0511, LR 0.0471, BRF 0.0466; LR fold-2 config 18 → 12 correction with
outer AP 0.0548 → 0.0581). Same folds for all models; preprocessing fitted inside folds; search spaces reasonable for
a course project; class imbalance handled by comparison of weighting strategies, correctly concluding that weighting
changes scale, not order. **The data do not support claiming any family is better**, and the project does not claim
it. The final choice of LR is justified by parsimony + calibration, not by AP, which is the coherent argument.

Additional model families are **not** recommended: the ablation (age 0.79 → age+smoking 0.85 → reduced 0.855 → full
0.895 ROC) shows the ceiling is information, not algorithm.

### Subgroup evaluation (new, training-only check)

Repetition-0 out-of-fold predictions of the primary model (training rows only; test untouched):

| Subgroup | Cases | Expected | O/E | Within-group ROC-AUC |
| --- | ---: | ---: | ---: | ---: |
| Female / Male | 256 / 203 | 254.3 / 204.3 | 1.01 / 0.99 | 0.84 / 0.87 |
| White / Black / Hispanic / Asian | 376 / 39 / 18 / 12 | 374.5 / 39.1 / 18.6 / 12.0 | 1.00 / 1.00 / 0.97 / 1.00 | 0.84 / 0.87 / 0.85 / 0.89 |
| AIAN / AIAN+other / Other | 8 / 5 / 1 | — | — | too few cases |
| Age 18–49 | 14 | 34.0 | **0.41** | 0.83 |
| Age 50–64 | 99 | 90.1 | 1.10 | 0.77 |
| Age 65–74 | 159 | 132.4 | **1.20** | 0.77 |
| Age 75–85 | 186 | 201.6 | 0.92 | 0.69 |

- Sex and race are near O/E 1 largely *by construction* (they are one-hot features), so this says little about fairness.
- **Age is mis-specified**: a single linear (logit-scale) age term cannot follow a lifetime-history prevalence that
  rises steeply and flattens/declines in the oldest group (survivors die). Overall slope ≈ 1 hides this.
- Within age bands, discrimination drops to 0.69–0.77, confirming that most of the ranking is age.
- Feasible to report: sex, 4 age bands, White/Black/Hispanic(/Asian) on **training OOF** (459 cases). Test subgroups
  (111 cases; 12 Black, 7 Hispanic, 3 Asian, 0 AIAN) are too small for anything but counts. No fairness claim is
  supportable either way.

---

## E. Problems and inconsistencies

### Critical
None found.

### High

**H1. "Good calibration" is overstated; the model is mis-calibrated across age bands and subgroup calibration was
never evaluated.**
- *Where:* abstract (`docs/report/main.tex`, "with good calibration"); §9.3 (`09_results.tex` "The logistic
  regressions are well calibrated"); §13 ("good calibration on the sample scale"); `README.md` results table;
  `docs/DEMO_GUIDE.md` ("Calibration is good"); model card ("No subgroup calibration check" is disclosed).
- *Evidence:* Section D table (O/E 0.41 at 18–49, 1.20 at 65–74, from `results/final_v1/cv/oof_all.csv.gz` rep 0).
  Test decile table is consistent: bottom five deciles 3 observed vs 5.9 expected.
- *Why it matters:* a professor asking "calibrated for whom?" will expose it; it is also a specification problem
  (linear age) that affects the coefficient reading.
- *Action:* do **not** refit the frozen primary model. Add a short "post hoc, training-only" paragraph + the age-band
  table; reword claims to "well calibrated overall on the sample scale (O/E, slope, deciles); calibration by age band
  is imperfect because age enters linearly". List age splines as future work, as a new versioned model.

### Medium

**M1. Pre-specification and "test once" are only self-attested.**
- *Where:* whole final pipeline arrived in commit `3411f5a` (2026-12-03 10:54) *after* the test evaluation
  (`test_run.json` 09:26 UTC = 10:26 local). `docs/PHASE_B_PLAN.md` P3 still prescribes **AP**-based C selection with
  no note that it was superseded.
- *Evidence:* file mtimes are consistent (superseded CV 10:10 → README 10:11 → CV 10:13–10:17 → train 10:18 → test
  10:26 → figures 10:26 → PDF 10:41); artifact hashes in the lock file match the committed artifacts; artifacts
  reproduce the test predictions to 3e-9. I found no evidence of post-test modification.
- *Why it matters:* "how do we know you didn't look first?" can only be answered with your word plus timestamps.
- *Action:* state it plainly in the presentation ("single commit; ordering evidenced by file timestamps, logs and the
  hash-locked test run"); add a superseded note to `PHASE_B_PLAN.md` P3. For future work, commit the frozen
  plan/artifacts before evaluating.

**M2. Test calibration slope reported without uncertainty.**
- *Where:* `tab-test-calibration.tex`, §9.10, §10.9, model card, README.
- *Evidence:* own stratified bootstrap 95% ≈ 0.92–1.21 (300 resamples).
- *Action:* report the interval or say "consistent with 1 (wide interval, 111 cases)". Don't call 1.05 "confirmation"
  of calibration.

**M3. Recent-diagnosis sensitivity slightly over-read.**
- *Where:* `09_results.tex` §9.7 ("Its lift over chance does not fall"; Table 13 caption "AP (lift) are comparable
  across cohorts").
- *Evidence:* CV lift 5.9× → 10.2× but test lift 6.3× → 5.6× (AP 0.0080 / prevalence 0.00143) and ROC 0.867 → 0.848.
  AP lift is not prevalence-invariant, so cross-prevalence lift comparison is only rough. Only 40 recent test cases.
- *Why it matters:* the claim "not driven only by long-term survivors" is reasonable on ROC-AUC, but recent cases are
  still measured after diagnosis (and nearer the work-up), so the analysis says nothing about pre-diagnosis
  identifiability.
- *Action:* rely on ROC-AUC (0.840 CV / 0.848 test vs 0.855 / 0.867); drop "lift does not fall"; add the
  post-diagnosis caveat.

**M4. Two raw files needed to rebuild the cohort are untracked, and the download script does not fetch them.**
- *Where:* `data/raw/nhis/adultpart20csv.zip`, `adultlong20csv.zip` (untracked); `data/README.md` says
  `scripts/download_data.py` downloads them; the script only fetches `adult{yy}csv.zip`.
- *Why it matters:* a teammate cannot run `build-cohort` from a clone (the error message does give the URL).
- *Action:* commit the two small zips (≈300 KB, like the other committed NHIS zips) or add them to
  `download_nhis()`; fix `data/README.md`.

**M5. `results/final_v1/test/test_predictions.csv.gz` is neither committed nor ignored.**
- *Why it matters:* it is the only row-level record of the single test evaluation and is cited by README/report as
  being in `results/final_v1/test/`. It can be regenerated from the artifacts (verified), but accidental deletion or an
  accidental commit are both possible. Contains public-use NHIS identifiers only (HHX-based ids, labels, weights).
- *Action:* decide explicitly: commit it (725 KB) for auditability, or add it to `.gitignore` and say so.

**M6. Thin literature context.**
- *Where:* `references.bib` has 13 entries, 11 cited; TRIPOD (`collins2015`) and XGBoost (`chen2016`) are in the
  bib but never cited, so they do not appear. No citation of established lung-cancer risk models (e.g. PLCOm2012,
  Bach, LLP — cited in the midterm report), of NHIS-based lung-cancer studies, or of survivor/prevalence bias
  literature.
- *Action:* cite TRIPOD where the reporting is described, cite PLCOm2012 in §2/§8.7 (it is the natural contrast:
  prospective, pack-years), cite XGBoost in §8.2.

**M7. Model-vs-proxy comparison: the paired, matched-workload result is the stronger evidence and is not presented.**
- *Evidence:* on test, at the proxy's workload the model finds 88 vs 74 cases (discordant 22 vs 8; exact McNemar
  p = 0.016, my post hoc calculation). At the recall-0.60 threshold the recalls differ (0.62 vs 0.67), so "same recall"
  is not matched on test.
- *Action:* optional; if mentioned, label it post hoc and descriptive. Do not change thresholds.

**M8. Uncertainty statements are correct but incomplete.**
- Bootstrap intervals hold the fitted model fixed (stated), so they omit fitting and selection variability. The PSU
  bootstrap drops resamples with zero cases, cannot vary single-PSU strata, and is not a full design-based variance
  estimator. CV fold SD describes partition spread, not a confidence interval. Say "test-sample variability only".

### Low

| # | Issue | Where | Action |
| --- | --- | --- | --- |
| L1 | Tiny, hard-to-read tables shrunk by `adjustbox`: Table 6 "how much each layer adds" (printed p.20) — the self-declared *key slide*; Table 4 (p.18), Table 5 (p.19), Table 11 (p.27), Tables 15–17 (p.30) | PDF | shorten the long row label in Table 6; split wide tables or move to landscape/appendix |
| L2 | 6 pages of front matter (TOC + LoF + LoT, pp.2–7) because list entries reuse full captions | `main.tex` | use short captions `\caption[short]{long}` or drop LoF/LoT |
| L3 | Fig. 4(b) (age panel, p.13) is small and its text unreadable | `04_eda.tex` | widen or replace with the new descriptive figure |
| L4 | Large white space: p.15 (half page after Table 2), p.21 bottom; p.43 holds only 3 orphan lines of the reproducibility listing | PDF | let floats move (`[htbp]`), keep the verbatim block together |
| L5 | One overfull hbox (10.7 pt) in a TikZ node | `main.log` | cosmetic |
| L6 | Architecture figure draws `predict.py → FastAPI → CLI/Streamlit`, implying the CLI goes through the API | `12_pipeline.tex` | draw `predict.py` → each consumer |
| L7 | README says latest test run "52 passed, 0 skipped"; a normal run gives 51 passed + 1 skipped (container test needs `LCP_API_URL`) | `README.md` §10 | add the qualifier (DEMO_GUIDE already has it) |
| L8 | PDF (built 10:41:23) predates the `pytest.xml` it cites (10:41:28) | `docs/report` | rebuild the PDF once before submission |
| L9 | `ratio_to_training_prevalence` ("1.8× training prevalence") can be heard as a relative risk | API, `app.py`, DEMO_GUIDE | say "ratio to the sample average score, not a relative risk" |
| L10 | Coefficient table: "odds ratio per SD" of one-hot dummies with all levels kept under L2 is not a category odds ratio | appendix E | keep the caveat; don't present coefficients as effect sizes |
| L11 | "Ever-smoking is not affected" (by reverse causation) is too strong: recall/reporting bias after diagnosis is possible | `07_why_modest.tex` | "much less affected" |
| L12 | `docs/modelling_findings_summary.html` still calls outer folds "held-out data"; midterm notebook/report use the pre-correction 149,928 population | docs | already flagged in FINAL_AUDIT; label as historical |
| L13 | Docker base image not digest-pinned; Starlette `httpx` deprecation warning | `Dockerfile`, tests | optional |

---

## F. Presentation readiness checklist

| Area | Status | Note |
| --- | --- | --- |
| Scientific narrative | **PASS** | consistent cross-sectional framing everywhere; no misleading claim found |
| Methodology | **PASS** | leakage-safe, nested, grouped, verified |
| Metrics | **PASS** | every headline value reproduced independently |
| Metric explanation | **WARNING** | excellent §10, but "good calibration" and recent-lift wording need qualification (H1, M2, M3) |
| Figures | **PASS** | all match data; one small EDA panel (L3) |
| PDF quality | **WARNING** | tiny key tables, long front matter, some white space (L1–L4) |
| README | **WARNING** | accurate; reproduction gap for two raw files (M4), test-count wording (L7) |
| Demo | **PASS** | I ran the image: health, valid and invalid requests behave as the guide says |
| Reproducibility | **WARNING** | inference reproducible without data; full rebuild blocked by M4; test predictions untracked (M5) |
| Docker | **PASS** | image runs, same artifact SHA, same probabilities |
| Limitations | **PASS** with H1 added | very thorough; subgroup/age calibration is the gap |

---

## G. Remaining work

| Priority | Task | Why it matters | Required for presentation? | Effort | Dependency |
| --- | --- | --- | --- | --- | --- |
| **1. Must fix before presenting** | | | | | |
| 1a | Qualify every "good calibration" claim; add the training-only age-band O/E table as a disclosed post hoc check | H1 — easiest question to lose on | Yes | 1–2 h | none (training OOF only) |
| 1b | Add test calibration-slope interval (or "consistent with 1, wide") | M2 | Yes | 30 min | none (existing predictions; no new decision) |
| 1c | Reword recent-diagnosis conclusion (ROC-based; drop "lift does not fall"; post-diagnosis caveat) | M3 | Yes | 20 min | none |
| 1d | Prepare a one-sentence answer on test independence evidence (single commit; timestamps; hash lock) | M1 | Yes (verbal) | 10 min | none |
| 1e | Enlarge Table 6 (the key slide) | L1 | Yes if shown | 20 min | rebuild PDF |
| **2. Should fix if time permits** | | | | | |
| 2a | Commit or fetch `adultpart20/adultlong20`; fix `data/README.md` | M4 | No | 20 min | — |
| 2b | Decide on `test_predictions.csv.gz` (commit vs ignore) | M5 | No | 5 min | — |
| 2c | Cite TRIPOD, PLCOm2012, XGBoost | M6 | Recommended | 30 min | rebuild PDF |
| 2d | Short captions; fix white space; enlarge small tables/figure | L1–L4 | No | 1 h | rebuild PDF |
| 2e | Superseded note in `PHASE_B_PLAN.md` P3; README test-count wording | M1, L7 | No | 10 min | — |
| 2f | Rebuild the PDF once after the above | L8 | No | 5 min | 1a–2d |
| **3. Future research** | | | | | |
| 3a | Age splines / non-linear age as a *new* versioned model, evaluated in CV (not on this test set) | H1 | No | 0.5 day | new run version |
| 3b | External or temporal validation (e.g. NHIS 2024 when available; other survey) | generalisability | No | days | data |
| 3c | Design-based variance (Taylor linearisation / replicate weights) for weighted metrics | M8 | No | 1 day | — |
| 3d | Prospective cohort with pack-years, quit time, dated COPD, incident diagnoses | the real early-detection question | No | out of scope | other data |
| 3e | Sensitivity excluding multiple-cancer cases | Q7 | No | 1 h | — |
| 3f | Decision-curve analysis | **not appropriate** now: no clinical decision exists for a lifetime-history target | No | — | — |
| **4. Optional engineering** | | | | | |
| 4a | Digest-pin the Docker base image; silence httpx deprecation | L13 | No | 15 min | — |
| 4b | Fix architecture arrow; API wording for prevalence ratio | L6, L9 | No | 15 min | — |
| 4c | Remove/label superseded demo artifacts (already listed in FINAL_AUDIT) | clarity | No | 15 min | your approval |

---

## H. Professor question preparation

| # | Question | Honest answer (known) | Unknown / limit |
| --- | --- | --- | --- |
| 1 | Why is AP so low? | Outcome prevalence is 0.41%; no-skill AP is 0.004. Our 0.024–0.025 is ~6× chance. Age + smoking already give most of it (age-only AP 0.012, +smoking 0.019). | Whether better features (pack-years, dated COPD) would raise it. |
| 2 | Then why is ROC-AUC 0.87? | ROC divides false alarms by 27,851 non-cases (12% FPR); precision divides them by 69 true positives. Both are correct; they answer different questions. | — |
| 3 | 2% precision — is the model useless? | For any clinical purpose, yes: it has no clinical use, by design. As a description, it concentrates reported histories 5× above base rate and flags 43% fewer adults than the age/smoking proxy for similar recall. | Usefulness for incident disease is unknown. |
| 4 | Why logistic regression? | Pre-specified for parsimony, calibration, interpretability. XGBoost was no better (ΔAP −0.002, 6/25 folds) and over-confident (slope 0.81 CV). E1/E2 showed no family wins. | — |
| 5 | Why does the full feature set do better, and why not use it? | COPD, self-rated health, BMI and current/former smoking add +0.024 AP in 25/25 folds, but they can be consequences of the diagnosis or work-up. NHIS doesn't date them, so the full result is an upper bound. | How much of that gap is genuine risk (COPD is a real risk factor) vs consequence. |
| 6 | Isn't this reverse causation anyway? | Partly, yes. Every answer is post-diagnosis for most cases; the reduced set is *less* exposed, not free of it. We say so. | Size of the residual bias. |
| 7 | Why isn't this early detection? | Cases were diagnosed a median 3 years before interview; nobody is observed before diagnosis; no follow-up. Early detection needs a screening/prospective cohort (Table 1). | — |
| 8 | Is the model calibrated? | Overall yes on the sample scale: O/E 0.97, slope 1.05 (≈0.92–1.21) on test; slope 0.99 in CV. **But** a training-only check shows it over-predicts below 50 and under-predicts at 65–74, because age enters linearly. | Calibration in the US population or any clinical population: not assessed; probabilities are sample-scale (0.41% vs 0.31% weighted). |
| 9 | You changed the C rule — isn't that tuning on results? | It was a training-only CV finding (AP can't see probability shrinkage; age-only slope 4.8), made before final fitting and before the test was read; superseded run kept. Log-loss is a proper scoring rule, the appropriate objective for a probability model. | The ordering is evidenced by timestamps and logs, not by a prior commit. |
| 10 | Was the test set really untouched? | It was described in the midterm (prevalence, PCA, proxy recall), never used for fitting, selection, tuning or thresholds; evaluated once by a command that refuses to rerun; artifacts hash-locked; I re-derived the test predictions from the artifacts. | No external timestamp; honest statement is "not untouched, but not used for any decision". |
| 11 | What about the survey design? | Weights pooled (annual/5; 2020 `WTSA_P` from the CDC partial file); models unweighted; weighted metrics are a sensitivity; PSU-cluster bootstrap on test only. | No design-based variance; CV ignores strata/PSUs; population-level performance not estimated. |
| 12 | Why no external validation? | No independent dataset with the same questions was in scope; one held-out split of the same survey is internal validation. | Generalisation beyond NHIS 2019–2023 is unknown. |
| 13 | Are the 25 fold scores independent? Is the SD a CI? | No and no. Folds share training rows; we report mean, SD, range and SD of repetition means, no significance tests. | — |
| 14 | Does the model just recognise long-term survivors? | Not mainly: with only cases diagnosed ≤ 2 y, ROC-AUC is 0.840 (CV) / 0.848 (test) vs 0.855 / 0.867. | Recent cases are still post-diagnosis; this cannot show pre-diagnosis identifiability. |
| 15 | What do the coefficients mean? Is smoking causal? | They are associations in survivors measured after diagnosis, on standardised one-hot columns under L2; not category odds ratios and not causal. | — |
| 16 | Is it fair across groups? | Overall O/E ≈ 1 by sex and the larger race groups (largely by construction); too few cases in AIAN/Asian/other to say anything; differences may reflect access to diagnosis and survival. | No fairness claim is supportable with 111 test cases. |
| 17 | Why is the recall target 0.60? | It is the proxy's training recall (0.61), fixed as a design constant to give a matched comparison; computed on all training rows (disclosed). | — |
| 18 | What would it take to make a real risk model? | A cohort followed over time with incident diagnoses, pack-years, quit time, dated COPD, family history; external and temporal validation; subgroup calibration. | — |

---

## I. Final recommendation

**Next steps, in order:** (1) apply the wording fixes for calibration (with the age-band table), the test slope
interval and the recent-diagnosis paragraph; (2) enlarge Table 6 and rebuild the PDF; (3) rehearse questions 8, 9 and
10 above; (4) if time permits, add the three citations and resolve the two untracked-file decisions. Do not retrain,
do not change thresholds, do not re-evaluate the test set.

1. **Is the project technically complete?** Yes. One shared pipeline, verified artifacts, API, Docker, tests and a
   generated report all work; I reproduced them. Only gap: two raw 2020 helper files are not obtainable from the repo
   or the download script (M4).
2. **Is the research scientifically defensible?** Yes, for the stated cross-sectional question, provided the
   calibration claim is qualified. The framing, leakage control and disclosure are strong.
3. **Are the metrics accurate?** Yes. Every headline and operating-point metric I could recompute matches; the only
   unverified value is the PSU-bootstrap interval (code reviewed, not re-run).
4. **Are they explained well enough for a professor?** Mostly — §10 of the report is very good. Missing: calibration
   uncertainty and subgroup/age-band calibration.
5. **Were the models evaluated adequately?** Yes for ranking, calibration overall and operating points, with correct
   handling of dependent folds. Not adequately for subgroup calibration.
6. **Is the final model choice justified?** Yes: simplest model, no worse ranking, better calibrated than XGBoost,
   chosen on stated principles, not on test results.
7. **Is the report academically presentable?** Yes with the Medium/Low fixes: content is strong; layout has tiny key
   tables, long front matter and a thin bibliography.
8. **Is the Docker demo ready?** Yes. I ran the image; responses match the guide and the local pipeline.
9. **Three most important remaining tasks:** qualify calibration claims and add the age-band check (H1); add the
   test slope interval and fix the recent-diagnosis wording (M2, M3); make Table 6 readable and rebuild the PDF (L1).
10. **Avoid claiming:** early detection, diagnosis, screening, or future risk; "predicts lung cancer"; "pre-diagnosis
    features"; "well calibrated" without "overall, on the NHIS sample scale"; that the model is better than USPSTF
    (it is compared to a proxy, not the guideline); that LR/XGBoost/BRF "wins"; that the 25 folds or the
    bootstrap give a full confidence interval; that the test set was never seen; that probabilities apply to the US
    population or a clinic; that coefficients are causal effects or category odds ratios; that the recent-diagnosis
    analysis shows features precede cancer.
