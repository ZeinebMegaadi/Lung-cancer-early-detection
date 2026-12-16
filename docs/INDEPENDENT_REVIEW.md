# Independent review: NHIS lung-cancer history model (`final_v1`), rare-event study and research platform

Reviewed 2026-12-06 on branch `feature/ml-engineering-completion`, including the uncommitted working tree. Reviewer
roles: epidemiology and population health, survey and rare-event statistics, ML validation, ML platform engineering,
responsible modelling. **Nothing protected was modified.** No model was refit and no evaluation was re-run. No
held-out participant-level prediction was read.

**How to read this.** Each section separates **Fact** (observed in code, artifacts or a command run today) from
**Assessment** (professional judgement) and **Recommendation**. "New" marks evidence that this review produced and
that the repository does not contain. Appendix A explains how it was computed.

---

## 0. Method, reverification and corrections to the brief

### 0.1 What was inspected

- **Source:** `src/lung_cancer_pipeline/*` (all modules), `api/main.py`, `web/*`.
- **Scripts:** `scripts/build_clean_dataset.py`, `build_regional_data.py`, `eda_analysis.py`, `supplementary_analysis.py`,
  `rare_event_study.py`, `posthoc_checks.py` and `experimental_v2.py`.
- **Saved evidence:** every aggregate CSV/JSON under `results/final_v1/`, `results/rare_event_v1/` and
  `results/experimental_v2/`; the manifests in `models/final_v1/`; `data/processed/cohort_summary.json`; and the logs in
  `results/final_v1/logs/`.
- **Documents:** the model card, methodology, RARE_EVENT_REPORT, TEMPORAL_VALIDATION_PROTOCOL, REPORTING_CHECKLIST and
  README; the report's title page, executive summary, coefficient appendix and generated tables.
- **Engineering:** Dockerfile, docker-compose, CI workflow and tests.

### 0.2 Reverified today

| Claim | Result |
| --- | --- |
| Test suite | **92 passed, 1 skipped** (the skipped test needs `LCP_API_URL`, i.e. a running container). The tests use a temporary `LCP_STATE_DIR` and `LCP_ROOT` (`tests/conftest.py:9`, `tests/test_end_to_end.py:59`). |
| Lint / format | `ruff check` and `ruff format --check` are clean |
| Artifact SHA-256 | `lr_reduced` `8aa1ec783746…`, `lr_full` `53a18c0096f7…` and `xgb_reduced` `89c0931f5ff0…` all match the manifests and the audit |
| Cohort hash | `a6e41a73…` equals the value in `cohort_summary.json`, the manifests and `rare_event_v1/run.json` |
| Protected evidence unchanged | `git diff HEAD` shows no change under `models/` or `results/final_v1/{cv,final,test}` |

**Not re-run** (still historical claims): Docker smoke 11/11, extended container checks 10/10, the live-container test,
report-number verification 14/14 and the dependency-lock check.

### 0.3 Corrections to the brief

1. **final_v1 uses no external contextual data.** `config.REGIONAL_EXCLUDED` (`src/lung_cancer_pipeline/config.py:72`)
   drops PM2.5, BRFSS smoking prevalence and USCS incidence. They appear only in the midterm EDA and feature
   engineering (`scripts/build_clean_dataset.py:194`) and in one exploratory ablation (`lr_reduced_regional` in
   `results/rare_event_v1/`). §3.3 reviews them in those roles.
2. **final_v1 has no separate calibration step.** Its probabilities are the logistic regression's own. Sigmoid and
   isotonic recalibration exist only inside the rare-event study.
3. **SMOTE was not run.** The reason given (10 of 11 inputs are categorical) is sound; see §4.3.

---

## 1. Executive verdict

This is an unusually honest and well-engineered small study. Its scientific yield is inherently limited by the
target. The main remaining risks are no longer leakage or over-claiming in the headline. They are:

- **(i)** a statistical reporting error and two kinds of unexamined heterogeneity (survey year, age band);
- **(ii)** an ambiguous estimand around survey weights, where the project is **more pessimistic than its own data
  support**;
- **(iii)** a candidate-model lifecycle with real engineering value but almost no scientific meaning;
- **(iv)** a "frozen before test" claim that is credible but only self-attested.

| Dimension | Verdict | One-line justification |
| --- | --- | --- |
| Scientific validity | **Defensible, narrow** | The question, target and conclusions are now aligned. The residual risk is in the details: reverse causation inside the "reduced" set, survivor bias, misclassification. |
| Data methodology | **Good, with gaps** | Cohort rebuilt from raw codes with asserted counts, re-interviews removed. Survey-year heterogeneity was not examined (New: it exists). |
| Modelling | **Appropriate and parsimonious** | Logistic regression is the right choice. Most of the signal is age plus ever-smoking. A systematic misfit by age band and by year remains. |
| Statistical evaluation | **Above typical, with errors** | The headline test O/E interval is wrong (about 8× too narrow). The PSU bootstrap is not rescaled. All test intervals hold the model fixed. |
| Reproducibility | **Strong locally, weak externally** | Lock file, hashes, synthetic end-to-end test and asserted counts. But the freeze is self-attested, the CI and raw-data checksums are untracked, and manifests carry no code commit. |
| Software engineering | **Good for its size** | Single shared pipeline, tests and typed API. Two code generations (midterm scripts and package) and documentation sprawl. |
| Platform governance | **Adequate for a single-user local demo only** | Sound state machine and integrity checks. In-process locks, one shared token, no actor attribution, and a candidate disclaimer that describes the wrong data. |
| User-facing transparency | **Good, one real conflict** | Framing is clear throughout. The prediction page shows an individual probability and an "×prevalence" multiplier, which the model card itself prohibits ("telling any individual their risk"). |

---

## 2. System reconstruction

```text
CDC FTP zips (adultYYcsv.zip, adultpart20/adultlong20)   scripts/download_data.py   [SHA256SUMS: untracked]
   │
   ▼  MIDTERM GENERATION (scripts/, ~4,000 lines)
build_clean_dataset.py ── recode 7/8/9→missing, target, 292 unknown-target rows removed
   │   ├─ join_regional() ← build_regional_data.py (4 regions × 5 years = 20 rows)  [midterm only]
   │   ├─ train_test_split(stratify=y, seed)  ← ROW-level 80/20 split, line 272 (the split still in use)
   │   └─ select_features() 67→38 (training rows), StandardScaler (training rows)   [not used by final_v1]
   ├─ eda_analysis.py / supplementary_analysis.py   ALL rows incl. future test rows (descriptive; weighted rates)
   └─ feature_extraction_pca.py                     training rows; PCA explored, not used
   │
   ▼  FINAL GENERATION (src/lung_cancer_pipeline, ~1,600 lines)
data.build_cohort()   clean CSV + raw zips → cohort.csv.gz (139,527 / 570)
   │   target recomputed from CANEV_A/LUNGCAN_A and asserted equal; 2020 re-interviews dropped → participant-level
   │   split; pooled weights WTFA_A/5 (2020: WTSA_P/5); PSTRAT/PPSU kept (never features); dx timing; counts asserted
   ▼
model.build()         derive smoking_ever → median-impute age → fixed-schema one-hot → scale → L2-LR | XGB
cv.run()              9 analyses × 5 reps × 5 grouped outer folds; inner 3 grouped folds: C by log-loss, thresholds
final.train()         rep-0 folds: C + thresholds on OOF → one fit → skops + manifest (SHA-256, allow-list, versions)
final.evaluate_test() frozen artifacts × 27,962 rows once; row + PSU bootstrap; lock file test_run.json
   │
   ├─ posthoc_checks.py      age-band O/E (training OOF); test slope CI (reads test predictions: a documented 2nd look)
   ├─ experimental_v2.py     age splines, subgroup calibration (training OOF)
   └─ rare_event_study.py    16 strategies on final_v1 folds (training rows; C fixed at 0.1)
   ▼
predict.py  ← api/main.py (FastAPI; web/ static site; /predict, /api/*)  ← docker-compose (127.0.0.1, model :ro)
   └─ registry.py + uploads.py: contribution (public) → approve → snapshot (content-addressed) → candidate training
      (80/20 split of the snapshot) → evaluated → approved → deployed; rollback to final_v1 always allowed
```

| Stage | Code | Assumptions / what can go wrong | Reproducible? | Docs accurate? |
| --- | --- | --- | --- | --- |
| Ingestion | `scripts/download_data.py` | CDC can re-release files. Checksums exist but `data/raw/nhis/SHA256SUMS` is untracked. | Yes, if checksums are committed | Yes |
| Cleaning / target | `build_clean_dataset.py`; `data.target_from_codes` (`data.py:44`) | Cases with an unknown cancer type (`CANEV_A=1`, `LUNGCAN_A` 7/8/9) are removed, not labelled 0. | Yes (asserted against the raw codes) | Yes |
| Split | `build_clean_dataset.py:272` | Row-level, not participant-level. Repaired by dropping re-interviews and asserting no overlap (`data.py:147`). | Yes | Yes (`modelling.py:105-111` records the history) |
| Cohort | `data.build_cohort` | **Depends on the midterm clean CSV.** The package cannot rebuild the cohort from raw files alone. | Yes, with both generations | Mostly |
| Context data | `build_regional_data.py` | 20 distinct values; crude (not age-adjusted) incidence; missing years filled from neighbouring years | Yes | Yes |
| EDA | `eda_analysis.py` | Uses all rows, including future test rows (disclosed) | Yes | Yes |
| Selection | `config.FEATURE_SETS` | Fixed a priori, so there is no per-fold selection | — | Yes |
| Preprocessing / model | `model.build` | Everything is fitted inside the pipeline on fit rows only | Yes (seeded; tested) | Yes |
| CV | `cv.run` | Folds share training rows, so they are not independent (acknowledged) | Yes | Yes |
| Thresholds | `metrics.thresholds` | Training-side out-of-fold predictions only | Yes | Yes |
| Test | `final.evaluate_test` | A single run is enforced only by a deletable lock file | Self-attested | **One interval is wrong** (§4.5) |
| Serving | `predict.py`, `api/main.py` | Single process (§6.2) | Yes | "never written to disk" is inaccurate (§6.4) |
| Lifecycle | `registry.py` | Single process, single administrator | Yes | Candidate disclaimer is wrong (§6.2) |

**Discrepancies found**

| # | Between | Discrepancy |
| --- | --- | --- |
| D1 | Report table `generated/tab-test-calibration.tex` vs statistics | Test O/E 0.970 is reported with "95% 0.95–0.99". That interval comes from a bootstrap that holds the 111 cases fixed. The PSU interval in the same file is 0.81–1.14; the exact Poisson interval is 0.80–1.17. The recent-diagnosis row has the same error (0.35–0.36 reported; Poisson 0.25–0.48). |
| D2 | Manifest limitation and `config.DISCLAIMER` vs data | "Probabilities are on the unweighted NHIS sample scale … not the US population." New: on training OOF, the **survey-weighted O/E is 0.979**. The marginal gap (0.41% vs 0.31%) comes from covariate composition, not from conditional miscalibration (§3.2). |
| D3 | `docs/REPORTING_CHECKLIST.md` 12d vs data | "Heterogeneity across survey years … not examined." New: it exists. O/E rises from 0.88 (2019) to 1.22 (2023); trend p = 0.011 (§3.5). |
| D4 | `docs/TEMPORAL_VALIDATION_PROTOCOL.md` vs git | "Committing this file fixes the plan." The file is untracked, so the plan is not yet fixed. |
| D5 | `docs/DEVELOPMENT.md` / CI claims vs git | `.github/` is untracked, so the CI has never run on GitHub. The real-data CI step is `continue-on-error`. |
| D6 | `api/main.py` docstring vs framework | "Uploaded files are … never written to disk by this code." True of this code. But Starlette spools file parts to a `SpooledTemporaryFile` (on disk above the spool size) before the handler runs. The 5 MB limit is enforced only through `Content-Length` (`api/main.py:133`), which a chunked request does not send. |
| D7 | `registry.train_candidate` (`registry.py:392`) vs reality | Every candidate manifest carries `C.DISCLAIMER`, which says the score is a probability "in the unweighted NHIS 2019-2023 training sample". A candidate is trained on an uploaded snapshot. |
| D8 | Model card "Prohibited uses" vs UI | The model card prohibits "telling any individual their 'risk'". `web/app.js:303-304` shows a large per-person probability and a "Relative to training prevalence ×" multiplier. |

---

## 3. Scientific validity assessment

### 3.1 Target and construct validity

**Fact.**

- `lung_cancer = 1` iff `CANEV_A == 1` and `LUNGCAN_A == 1` (`data.py:44-52`). Unknown answers (292 rows) are removed.
- Cases are prevalent: the median time since diagnosis is 3 years. 219 cases were diagnosed ≤ 2 years before
  interview, 321 more than 2 years before, and 30 cannot be timed.
- **209 of 570 cases (37%) report more than one cancer** (`cohort_summary.json: cases_multiple_cancers`).
- The NHIS universe is the civilian non-institutionalised household population.

**Assessment.** The target is valid for one question: *describing who, among living household adults, reports a
lung-cancer history*. It is not valid for prediction of incidence, screening or clinical identification. Specific
threats, in order of importance:

1. **Survivorship.** People who died before interview, or who live in institutions or hospice care, cannot be cases.
   Every association with a prevalent-case outcome mixes the association with *getting* the disease with the
   association with *surviving* it. Smoking and socioeconomic status affect both, so their associations here are
   biased for incidence in an unknown direction.
2. **Misclassification.**
   - With 37% of cases reporting multiple cancers, some "lung cancer" reports may be metastases from other primaries,
     or second primaries.
   - Self-report agreement with registries varies by cancer site. The project does not quantify it, and could not
     without linkage.
3. **Timing.** Every predictor is measured at interview. The diagnosis can precede it by decades, and
   `LUNGAGETC_A` and age are top-coded at 85.
4. **Year comparability.** 2019–2023 share the redesigned questionnaire. I found no committed item-by-item codebook
   comparison of `CANEV_A` / `LUNGCAN_A` wording and universe for 2019–2023; the temporal protocol lists this as
   unverified even for 2024–2025. This is low risk but missing evidence.

**Communication.** The title, executive summary, README §2, API description and site banner all state the limitation
correctly. Residual wording risks:

- "risk profiling" in the report subtitle;
- the repository name (`…early-detection`; acknowledged in the README);
- the individual multiplier on the prediction page (D8).

### 3.2 NHIS survey design and the estimand

**Fact.**

- The pooled weight is `WTFA_A / 5`, with 2020 using `WTSA_P / 5` for non-re-interview rows (`data.py:114-115`).
  `PSTRAT` and `PPSU` are kept and never used as features.
- Models are fitted unweighted. Weighted AP, ROC-AUC, precision and recall are reported as "a sensitivity, not
  design-based".
- Test intervals use a row bootstrap and a PSU-within-stratum bootstrap (`metrics.py:104-128`).
- The midterm produced some design-based odds ratios (`results/tables/design_based_odds_ratios.csv`).
- Design structure, from the training rows (New):
  - 52 strata, with **5–20 pseudo-PSUs per stratum**;
  - Kish design effect of the weights 1.56;
  - **effective number of cases ≈ 330 of 459** under weighting.

**New evidence: the probabilities are approximately population-calibrated.** On training OOF (repetition 0),
Σw·y / Σw·p = **0.979**. The weighted mean prediction is 0.315%, against a weighted prevalence of 0.308%.

**Why this happens, and why it matters.** NHIS selection and weight adjustments act mainly through geography and
demographics, that is, through covariates. If selection is ignorable given the model's inputs, then P(Y | X) is the
same in the sample and in the population. An unweighted model then estimates population conditional probabilities,
and the sample's higher marginal prevalence (0.41%) simply reflects that the sample is older. The current wording
("sample scale, not population") conflates marginal prevalence with conditional calibration. It is conservative, not
dangerous. But it hides the real population-level problem: **18–49-year-olds are 53.6% of the weighted population,
and their weighted O/E is 0.32.**

Ignorability is not proven. Weights also adjust for nonresponse, and nonresponse plausibly depends on health status
(for example, among cancer survivors). A **DuMouchel–Duncan check** settles this on training rows: compare weighted
and unweighted coefficients, or test interactions of each coefficient with the weight.

**What each interpretation requires.**

| Interpretation | Requires | Current status |
| --- | --- | --- |
| Predictive modelling on sampled records | Participant-separated splits; metrics are defined for a population *distributed like the NHIS sample* (not a natural population) | Done well |
| Survey-weighted descriptive analysis | Design-based estimators: Taylor linearisation or replicate methods. For a with-replacement PSU bootstrap, Rao–Wu rescaling (resample n_h − 1 PSUs). Domain estimation for subgroups. A defined target population (civilian non-institutionalised adults, average of 2019–2023). | Weighted rates in the EDA, a few design-based ORs; no design-based variance for model metrics |
| Population-level predictive performance | Weighted performance and calibration metrics with design-based variance; a statement of the target population | Weighted point estimates only |
| Combination (recommended) | Unweighted fitting (efficient; ignorable given X, to be checked), with performance and calibration reported **both** for the sample and design-weighted for the population | Partly done; the language should change |

**Can weights go into each component?**

- **Model fitting.** `sample_weight` works for LR and XGB. It is a pseudo-likelihood: its coefficient variance needs
  a sandwich or design-based estimator, and with L2 the penalty's effective strength depends on how the weights are
  normalised. It reduces effective events (459 → ≈ 330). It helps only if selection is non-ignorable given X.
- **Calibration.** Weighted O/E and weighted slope estimate population calibration directly. This is cheap and
  should be reported.
- **Precision and recall.** Weighted versions estimate population PPV and sensitivity. PPV moves with prevalence.
  The test already reports `precision_w` 0.021 and `recall_w` 0.59.
- **AP and ROC-AUC.** `sklearn` accepts weights. These are plug-in estimators, and their variance must be
  design-based.
- **Subgroups.** This needs domain estimation. The event counts are the binding constraint, not the method.
- **Generalisation.** Weights make no claim about other populations or years.

### 3.3 External contextual data and ecological validity

**Fact.**

- NHIS public files give only the 4 Census regions. The joined table has 20 region-year values
  (`data/clean/regional_context.csv`).
- PM2.5 is an unweighted mean of state means of monitor values.
- BRFSS gives current-smoking prevalence.
- USCS gives a **crude** rate (`COUNT / POPULATION`, `build_regional_data.py:116-118`), not age-adjusted.
- Missing years are filled from neighbouring years (`build_regional_data.py:131-136`).
- Ablation result: +0.0012 AP, 19/25 folds, Nadeau–Bengio 95% −0.0009 to +0.0033. Not adopted.

| Feature | What it really measures | Problem | Recommendation |
| --- | --- | --- | --- |
| `pm25_mean` | Contemporaneous regional context (range 5.8–8.7 µg/m³) | Not individual exposure. The wrong exposure window: lung cancer latency is decades, and diagnoses precede the measurement. No real contrast across 4 huge regions. | **Remove** from predictive work; future research only, with restricted geocodes and historical exposure |
| `smoking_rate` | Regional prevalence of *current* smoking | An ecological proxy for a variable already measured individually; contemporaneous, not historical | **Remove**; at most a contextual sensitivity analysis |
| `lung_cancer_incidence` | Regional crude rate of the outcome process | Outcome contamination in the conceptual sense ("regions with more lung cancer have more survivors"), not mechanical leakage: the sample's own cases are a negligible share of registry counts. The crude rate also re-encodes age structure. | **Exclude** from any model; descriptive EDA context only |
| All three together | ≤ 3 degrees of freedom over 20 cells, i.e. **region-year fixed effects** | Cannot be attributed to any exposure. Confounded with survey operations (2020 mode). **Plausibly absorbing the year calibration drift of §3.5.** | If revisited, decompose: year indicators alone, region indicators alone, then the context variables |

The ecological fallacy is the core issue. Attaching a region-year mean to each respondent and reading the coefficient
as an individual exposure effect is exactly that fallacy. The midterm RQ3 analysis (n = 20 region-years) is
ecological and should be labelled so. The current exclusion from final_v1 is the correct decision.

### 3.4 Reverse causation inside the "reduced" set

The repository already says the reduced set is "not pre-diagnosis". Specific mechanisms deserve naming:

- **income:** financial toxicity after diagnosis lowers income (`income_group_Below poverty` has the largest
  *positive* socioeconomic coefficient, +0.121 per SD);
- **ever_ecigarette:** e-cigarettes are used in quit attempts after a diagnosis. New: young e-cigarette users are
  over-predicted (O/E 0.30) while older users are under-predicted (O/E 1.28–1.53);
- **heart disease / hypertension:** cardiotoxic treatment, shared causes;
- **asthma:** pre-diagnostic misattribution of symptoms.

Only age, sex, race/ethnicity, education and **ever**-smoking are plausibly fixed before diagnosis. A **strictly
pre-diagnosis** sensitivity set built from these five is the honest lower bound. Most of the performance is already in
age plus smoking (§4.1).

### 3.5 Temporal heterogeneity (New)

Training OOF (repetition 0), observed vs expected, with exact Poisson 95% intervals:

| Year | Cases | Expected | O/E (95%) |
| --- | ---: | ---: | --- |
| 2019 | 91 | 103.5 | 0.88 (0.71–1.08) |
| 2020 | 60 | 68.5 | 0.88 (0.67–1.13) |
| 2021 | 94 | 96.1 | 0.98 (0.79–1.20) |
| 2022 | 93 | 91.5 | 1.02 (0.82–1.25) |
| 2023 | 121 | 99.2 | **1.22 (1.01–1.46)** |

A calibration-in-the-large trend (logistic, offset = logit p) gives **+0.083 logit per year** (SE 0.033, p = 0.011),
an odds ratio of 1.09 per year. The weighted prevalence also rises, from 0.277% to 0.341% (`results/tables/rate_by_year.csv`).

**Implications.**

1. The pooled O/E ≈ 1 averages under-prediction late and over-prediction early.
2. On NHIS 2024–2025, O/E > 1 is the *expected* result. The protocol should state the expected value from this trend
   before scoring, so that the temporal check tests something.
3. Possible causes, not identifiable here:
   - improving survival (more prevalent survivors);
   - population ageing beyond the age term;
   - the 2021 USPSTF screening expansion (more early-stage, survivable diagnoses);
   - 2020 mode effects.

**Caveats.** This is exploratory: one repetition, rows treated as independent, no design-based variance.

---

## 4. Modelling and statistical assessment

### 4.1 Model selection and complexity

**Fact.**

- About 29 free parameters (one-hot with all levels plus L2) for 459 events: roughly 16 events per parameter.
- C = 0.1 was chosen in 25 of 25 folds, and out-of-fold AP and log-loss are flat for C ≥ 0.1
  (`final/final_models.csv`: AP 0.0241 at every C ≥ 0.1). Regularisation is therefore close to irrelevant.
- CV calibration slope 0.99, i.e. negligible overfitting.

| Analysis (CV, 25 folds) | AP | ROC-AUC | Slope | Flagged at recall ≥ 0.60 | Precision there |
| --- | --- | --- | --- | --- | --- |
| LR, age only | 0.0116 | 0.793 | 1.02 | 22.4% | 0.011 |
| LR, age + ever-smoking | 0.0187 | 0.846 | 1.01 | 13.7% | 0.018 |
| **LR, reduced (final_v1)** | **0.0244** | **0.855** | **0.99** | **12.5%** | **0.020** |
| XGB, reduced (untuned) | 0.0223 | 0.851 | 0.81 | 13.9% | 0.018 |
| LR, full (possible post-diagnosis features) | 0.0484 | 0.895 | 1.01 | 7.6% | 0.033 |
| USPSTF-age/ever-smoking proxy rule | — | — | — | 21.4% | 0.012 |

**Assessment.**

- **Logistic regression is the professional choice.** It matches XGB on ranking, has a far better slope (paired
  Δslope −0.18 for XGB, 0 of 25 folds better), is interpretable and is sized correctly for the events. A simpler model
  is right when (a) a flexible learner adds nothing measurable, (b) calibration matters, and (c) the coefficients must
  be explained. All three hold.
- **Incremental value is small.**
  - Reduced over age plus ever-smoking: ΔAP +0.0057 (24/25 folds), ΔROC-AUC +0.009, and about one percentage point
    less workload at equal recall.
  - Permutation importance: age 0.0129 and smoking 0.0106. Every other field is ≤ 0.0018, with an SD larger than its
    mean.
  - The model is essentially a smooth age-by-smoking score.
- **The headline comparator is the weak one.** "12.4% flagged vs 21.8% for the proxy" compares a fitted model with
  a coarse rule designed for a different purpose. The fair comparator is the fitted age + ever-smoking LR, which the
  report already tabulates. Most of the "gain over the proxy" comes from fitting age continuously, not from the nine
  extra fields.
- **XGB evidence.** "XGBoost matches but does not beat" holds for an untuned default. The historical nested tuning in
  E2 (37 features) also found nothing, so missing non-linearity is unlikely to be a large signal. However,
  `AUDIT_PHASE_A.md` says "Underfitting: No", and that is too strong: §3.5 and §4.5 show systematic residual structure
  by year and age band that targeted, pre-specified terms would test more efficiently than a tree ensemble.
- **Full vs reduced.** ΔAP +0.024 in 25 of 25 folds is real but attributable to probable consequences of the
  diagnosis. Not adopting it is correct.

### 4.2 Features, stability and interpretation

- **Selection stability is a non-issue** for final_v1: the feature sets are fixed a priori (`config.py:45-62`). The
  midterm's data-driven selection (67 → 38, training rows) only fed the historical E1–E3.
- **VIF / PCA.** The maximum VIF of 7.5 is irrelevant for prediction. PCA on one-hot survey indicators improves
  neither prediction nor interpretation. Keeping it as a documented EDA exercise and not using it is correct.
- **Coefficient stability across folds cannot be assessed: missing evidence.** `cv.outer_task` saves C, metrics and
  thresholds, but not per-fold coefficients. Only the final fit's coefficients exist.
- **Interpretation hazard.**
  - Per-SD coefficients of one-hot dummies, all levels kept, under L2, are deviations from the average adult, not
    category contrasts. The appendix caption says so (`docs/report/sections/appendix.tex:75-77`), but "odds ratio per
    SD" of a 0/1 column is still easy to misread.
  - Standardising rare dummies before L2 also weakens the penalty on rare categories, which is negligible at C = 0.1.
  - For association statements, fit a separate reference-coded, unpenalised (or Firth) model with confidence
    intervals, and keep it apart from the prediction model.
- **Missing data.** The Unknown category is fine for prediction: missingness is ≤ 3.5% for smoking and ≤ 0.2% for the
  conditions. It would bias association estimates, but none are claimed.
- **Seeds and splits.** The SD of the repetition means (AP 0.0011) is small next to the fold SD (0.0051). The
  conclusions do not depend on the fold seed.

### 4.3 Rare-event methodology (`results/rare_event_v1/`)

The table below summarises paired CV against unweighted LR (ΔAP with the Nadeau–Bengio 95% interval) and the
operating point at a training-chosen recall ≥ 0.60.

| Strategy | Problem it addresses | Ranking (ΔAP, NB 95%) | Calibration (O/E; slope) | Operating point (flagged %) | Verdict |
| --- | --- | --- | --- | --- | --- |
| Class weight 5 / 20 / balanced | The model "ignores" the minority class at 0.5 | −0.0001 / −0.0006 / −0.0015, all intervals span 0 | 0.21 / 0.064 / **0.014** | 12.6 / 12.7 / 13.0 | Changes the **implied prior** (mostly the intercept), not the ranking. Its only "benefit" is a threshold move that a threshold rule already does. Rejected correctly. |
| Random oversampling 1:1 | Same | −0.0014 (−0.0033, +0.0005) | 0.014 | 13.0 | Equivalent to integer weights, plus duplicate-row variance |
| Random undersampling 1:10 | Same, plus speed | −0.0010 (−0.0030, +0.0010) | 0.055 | 12.6 | Discards most non-cases; more variance; no gain |
| Balanced + sigmoid | Restore calibration after weighting | −0.0017 | 0.998; 1.03 | 13.1 | A round trip back to the start with extra complexity |
| Random forest (± balanced) | Non-linearity | −0.0027 / −0.0034 | 1.00 / 0.021 | 12.7 / 13.9 | No gain |
| XGB, scale_pos_weight √r / r | Imbalance in boosting | −0.0027 / −0.0033 | 0.085 / 0.018 | 14.8 / 17.8 | Full weighting also lowers ROC-AUC (0.835) |
| XGB + sigmoid / isotonic | Calibrate boosting | −0.0022 / −0.0019 | 1.00 / 1.00; slope 1.10 / 0.96 ± 0.16 | 14.0 / 13.1 | Isotonic slope SD is the largest of any strategy: a step function fitted on about 120 cases per calibration fold is unstable. Sigmoid is more stable but over-corrects. |
| Regional (ablation) | Context signal | +0.0012 (−0.0009, +0.0033), 19/25 | 0.999 | 12.4 | Not established; possibly the year effect (§3.3) |

**Assessment.** The conclusions are appropriately cautious, and the post hoc nature of the selection rule is
disclosed. Points a statistician would add:

1. **What the Nadeau–Bengio correction assumes.** It inflates the variance by (1/J + n_test/n_train), a
   correlation heuristic derived for repeated random subsampling. For repeated k-fold this is the Bouckaert–Frank
   usage: acceptable but approximate. Its accuracy depends on the true correlation between fold estimates, which is
   not estimated.
2. **No multiplicity adjustment** across 14 comparisons. It does not matter here because nothing excludes zero, but it
   would if anything did.
3. **Mild leakage across the study's folds.** `LR_C = 0.1` (`scripts/rare_event_study.py:50`) was selected by
   final_v1 on *all* training rows, including each study fold's validation part. It also slightly favours
   `lr_unweighted`, which is the configuration C was tuned for. The practical effect is negligible because AP is flat
   in C, but it should be stated.
4. **Tree models were not tuned in this study.** "Trees add nothing" therefore rests on E2, not on this study.
5. **Fold wins.** Treating 19/25 fold wins as weak evidence is correct. They are 5 re-partitions of the same 459 cases.

### 4.4 Performance metrics

**Fact.** The metric suite is complete, and `metrics.py` correctly separates ranking, calibration and operating
points. Accuracy is dismissed for the right reason (the majority rule gets 99.59%).

**Assessment.**

- **Scaled Brier is the most honest single number and is under-used.** It is 0.0098 in CV and 0.011 on test: the
  model explains about 1% of the outcome's Brier variance. Almost everybody's prediction is close to the base rate.
  It should sit next to every ROC-AUC 0.86. ROC-AUC is age-driven: age alone gives 0.79, and within age bands it is
  0.69–0.83.
- **Order of presentation:** (1) prevalence and no-skill references; (2) discrimination, AP before ROC-AUC; (3)
  calibration, with scaled Brier; (4) operating points at matched recall or workload; (5) subgroups. Never a composite
  score.
- **Recall is a property of the threshold, not of the model.** A model with higher recall at 0.5 but worse
  calibration is not an improvement. The right comparison is at matched recall or matched workload, which the
  project does.
- **Weighted vs unweighted AP diverge on test** for `lr_full` (0.066 vs 0.082) and XGB (0.023 vs 0.032). With 111
  cases, weights add noise. Do not interpret the difference.
- **NPV (~0.998) and specificity** are dominated by prevalence. Report them only with that framing.

### 4.5 Calibration

**What can legitimately be claimed.** In participant-grouped CV on NHIS 2019–2023 training rows (unweighted), and on
one held-out random split of the same survey, the mean predicted probability matches the observed proportion overall:

- O/E 0.998 in CV and 0.97 on test (exact Poisson 95% 0.80–1.17);
- logistic calibration slope ≈ 1 (CV 0.99; test 1.05, 0.91–1.21);
- weighted training-OOF O/E 0.98.

Calibration is **not** adequate within age bands or across survey years:

| Group | O/E | Note |
| --- | --- | --- |
| Age 18–49 | 0.41 (95% 0.22–0.68) | 14 cases |
| Age 65–74 | 1.20 (95% 1.02–1.40) | |
| Within 75–85 | slope 0.71 | |
| Survey years | 0.88 → 1.22 | §3.5 |

These are calibrated *conditional probabilities of reporting a lifetime history*. They are not individual cancer
probabilities.

**Statistical errors to correct.**

1. **D1.** The row bootstrap (`metrics.py:112-115`) resamples cases and non-cases separately, so the number of cases
   is fixed at 111. For O/E the numerator then never varies, and the interval (0.95–0.99) reflects only variation in
   the expected count. Use the PSU interval already in `test_metrics.csv` (0.81–1.14) or an exact Poisson interval
   (0.80–1.17). Note that the reported interval wrongly *excludes* 1. AP and scaled-Brier row intervals are also
   conditional on the case count; the effect is milder there, and the PSU intervals happen to be close.
2. **PSU bootstrap without Rao–Wu rescaling.** Drawing n_h PSUs with replacement understates the variance by a factor
   of (n_h − 1)/n_h. With 5–20 PSUs per stratum that is 5–20% of the variance, or 2.5–10% of the interval width:
   small, but systematic.
3. **All test intervals hold the fitted model fixed.** They exclude training-sample variability (acknowledged). The
   CV spread across folds is the evidence about procedure variability, and it is not a confidence interval.

**Age-band miscalibration: hypotheses (New, exploratory).** Splines did not remove it
(`results/experimental_v2/`). The age × e-cigarette pattern is consistent with a mis-specified e-cigarette effect:

| Age band | E-cigarette users: O/E (observed / expected) | Non-users: O/E (observed / expected) |
| --- | --- | --- |
| 18–49 | 0.30 (5 / 16.7) | 0.55 (9 / 16.4) |
| 65–74 | 1.53 (34 / 22.2) | — |
| 75–85 | 1.28 (11 / 8.6) | — |

E-cigarette use marks heavy smoking or cessation in older adults, and is common and unrelated to lung cancer in young
adults. Smoking does not explain the young band: never- and ever-smokers aged 18–49 both have O/E ≈ 0.4. With 14
young cases this is hypothesis-generating only. The proper test is a pre-specified, training-only CV of
`age × ever_ecigarette` and `age × smoking_ever` terms (Appendix B, S6).

**Transportability.** There is no evidence of transport to other populations or later years, and the year trend
predicts that the intercept will need updating.

### 4.6 Decision threshold

**Fact.**

- `recall_0.60` is the highest threshold with training-OOF recall ≥ 0.60 (`metrics.py:67-84`, `final.py:106`). It is
  0.00975. Across the 25 CV folds it ranges 0.0089–0.0105.
- The target 0.60 is an E3 design constant matching the proxy's recall (0.61).
- Threshold transfer was checked: refitted in-sample recall is 0.63 at the same threshold
  (`final/threshold_transfer.csv`).
- On test: 12.4% flagged, recall 0.62 (0.53–0.71), precision 0.020, so **about 49 false positives per true flag**.
  Population-weighted: 8.8% flagged, recall 0.59.

**Assessment.**

- The threshold was chosen only on training data and pre-specified. But it is a **comparison device** ("the proxy's
  sensitivity"), not an operating policy. It has no operational meaning, because no action follows a flag.
- The proxy recall that set the constant was first computed in the midterm on all adults, including test rows
  (`supplementary_analysis.py:338`). The influence is trivial but should be stated.
- **The model cannot support screening or diagnosis:**
  - the outcome is a prevalent history, not undiagnosed disease;
  - the inputs are post-diagnosis answers;
  - there are no pack-years or quit-years;
  - PPV is 2% for a *history*;
  - there is no follow-up and no clinical pathway.
- Decision-curve analysis is correctly absent. There is no action whose harm and benefit could define a threshold
  probability.

### 4.7 Validation architecture and adaptive overfitting

**Verified in code.**

- Participant separation is asserted at three levels (`data.py:146-147`, `cv.py:112-118`, `final.py:272-273`).
- Folds are stratified and grouped (`StratifiedGroupKFold`). Seeds are 42–46.
- Inner folds partition outer-training rows (asserted, `cv.py:61-64`).
- C and thresholds come from inner folds. Preprocessing is fitted inside the pipeline. Feature sets are fixed.
- `load_cohort` refuses test rows without `allow_test=True` (`data.py:217-221`).

**Adaptive-analysis exposure** (none changes a result; together they mean the test is "seen once by code, and the
claim is self-attested"):

1. The midterm EDA and the proxy baseline used all rows, including test rows (disclosed).
2. The C-selection rule changed after the first CV run (training only; disclosed).
3. The post hoc test-slope interval re-read the test predictions (disclosed as post hoc).
4. **Timeline** (`results/final_v1/logs`, git):
   - CV ran 10:13–10:17:47 (local, UTC+1);
   - training finished at 10:18:21;
   - the test finished at 10:26:03;
   - the artifacts first entered git at **10:54:39** (`3411f5a`), *after* the test.
   The "frozen before test" claim rests on self-written timestamps and a deletable lock file. It is credible, because
   the 8 minutes leave no room for iteration, but it is not externally verifiable.

**Random vs temporal validation.** These answer different questions:

| Design | Question answered | Fits this project? |
| --- | --- | --- |
| Random participant split (current) | Reproducibility of the association structure in exchangeable draws from 2019–2023 | Yes (internal validity) |
| Year holdout (e.g. train 2019–2022, test 2023) | Does it transport to the next year? | Yes. It would expose the §3.5 drift. Must be run **only within training rows** to protect the test set. |
| Rolling origin (2019 → 2020, 2019–20 → 2021, …) | Stability of transport | Too few cases per year (60–121) for stable estimates; descriptive only |
| Leave one year out | Is any year anomalous (2020 mode)? | Yes, as a sensitivity on training rows |
| Temporal external (NHIS 2024–2025) | Transport to the future, untouched data | **Yes**. This is the protocol, but it must be committed first (D4). |

### 4.8 External validation requirements

A valid external dataset needs:

- **an identical construct:** an "ever told by a doctor" history item, or a deliberately different one that is
  analysed as such;
- **the same eleven inputs** with compatible codes, an Unknown policy and age top-coding;
- **participants independent** of 2019–2023 (no re-interview panels);
- **a documented design** (strata, PSUs, weights);
- **≥ 100–200 events**, so that a calibration slope can be estimated with useful precision.

**A future NHIS release is not automatically suitable.** 2025 has a new sample design (46 strata, new PSU coding; see
the protocol). Item wording, the interview mode and possible panels must be checked. Being a "future NHIS" makes it a
*temporal*, not an external, validation: it is the same survey programme and population frame. Non-NHIS surveys
(BRFSS, MEPS, HINTS) differ in item wording and design, so they would be validations of a *related* construct.

---

## 5. Leakage and validity risk register

| # | Risk | Evidence | Severity | Status | Impact | Recommendation |
| --- | --- | --- | --- | --- | --- | --- |
| 1 | Post-diagnosis predictors (COPD, self-rated health, BMI, current vs former smoking) | `config.py:62-70`; full − reduced ΔAP +0.024 (25/25) | High (for `lr_full`) | Confirmed mechanism | `lr_full` overstates separability | Keep as an upper bound only (done) |
| 2 | Post-diagnosis predictors in the *reduced* set (income, e-cigarette, heart disease, hypertension, asthma) | §3.4; age × e-cigarette O/E pattern | Medium | Plausible, partly evidenced | Associations not interpretable as pre-diagnosis | Add a strictly pre-diagnosis sensitivity set (S1) |
| 3 | Row-level midterm split with re-interviews (2,024 test rows were people already in training) | `build_clean_dataset.py:272`, `modelling.py:105-111` | Was high | **Resolved**: re-interviews dropped; overlap asserted | — | None |
| 4 | EDA and proxy baseline computed on all rows, including test | `eda_analysis.py`, `supplementary_analysis.py:338` | Low | Confirmed, disclosed | Researcher exposure to test-row marginals | Keep disclosed |
| 5 | Regional features: region-year aggregates of the outcome process (USCS) and contemporaneous exposure | `build_regional_data.py`; 20 values | Medium (if used) | Risk; not in final_v1 | Ecological, outcome-proxy | Exclude; decompose if revisited |
| 6 | Imputation, scaling or encoding outside folds | `model.build`; midterm scaler fitted on training rows | — | **Not present** in final_v1 | — | None |
| 7 | Feature selection outside CV | Fixed sets; midterm selection on training rows only | Low | Not present in final_v1 | — | None |
| 8 | PCA outside folds | Training rows; unused | — | Not present | — | None |
| 9 | Thresholds tuned on validation or test | `metrics.thresholds` on inner OOF | — | Not present | — | None |
| 10 | Rare-event C taken from a fit on all training rows | `rare_event_study.py:50` | Low | Confirmed | Slight favouring of `lr_unweighted`; AP flat in C | State it; nest C if the study is re-run |
| 11 | Test seen more than once | Lock file; post hoc slope CI; artifacts committed after test | Low–medium (credibility) | Self-attested | Unverifiable single-look claim | Tag and commit before any future evaluation; timestamp externally (S/R7) |
| 12 | Calibration drift by survey year | §3.5: trend p = 0.011 | Medium | **Confirmed (New)** | Pooled O/E hides drift; temporal transport | Report it; pre-state expectations; year-aware recalibration as a candidate only |
| 13 | Calibration misfit by age band | posthoc + experimental_v2 | Medium | Confirmed | Over-prediction for 54% of the population | Test interactions (S6); report on the dashboard |
| 14 | Outcome misclassification (multiple cancers 37%, metastases, recall) | `cohort_summary.json` | Medium | Potential | Attenuation, noise in the target | Sensitivity excluding multi-cancer cases (S3); linkage study (R3) |
| 15 | Survivor and institutional selection | NHIS universe; median 3 years after diagnosis | High (for any incidence claim) | Structural | Associations mix incidence and survival | Already disclosed; analyse by time since diagnosis (R1) |
| 16 | Wrong uncertainty for test O/E | D1 | Medium (reporting) | **Confirmed (New)** | False impression of slight, "significant" over-prediction | Replace with PSU or Poisson intervals |
| 17 | Duplicate persons across years other than the 2020 panel | NHIS samples independent households each year | Low | Not evidenced | — | Re-check if 2024–2025 contain panels (protocol already lists this) |
| 18 | Candidate trained and evaluated on the uploader's own population and split | `registry.py:301-339` | High (for any claim of improvement) | Confirmed by design | "Home advantage"; adaptive overfitting through re-uploads | Fixed, governed benchmark (§6.2) |

---

## 6. Professional engineering assessment

### 6.1 Pipeline architecture

**Strengths**

- One `Pipeline` object serves CV, the final fit and inference (`model.build`), which removes train/serve skew by
  construction.
- `config.py` is the single source of settings. Counts are asserted, and the schema lives in the manifest.
- `load_cohort` refuses test rows by default, and the test evaluation has a lock file.
- Tests are isolated through `LCP_ROOT` and `LCP_STATE_DIR`, and there is a synthetic end-to-end test.

**Weaknesses**

- **Two code generations.** About 4,000 lines of midterm scripts (with `modelling.py` alone 1,338 lines) sit next to
  the 1,600-line package, and the package's `build_cohort` depends on the midterm clean CSV. A new engineer must run
  both generations in order to rebuild from raw files.
- **Documentation sprawl.** There are 17 Markdown documents in `docs/`, at least six of them audits or plans. Several
  restate numbers, so drift is likely, as D3 and D4 show. Consolidate into one methodology, one model card, one change
  log, and an archive.
- **Three front-ends** (`app.py` Streamlit, `web/`, the FastAPI docs) for one model.
- **Configuration is edited in source.** That is fine at this scale. A run-scoped YAML is not needed.

### 6.2 Model registry and candidate lifecycle

**Present and correct:**

- content-addressed snapshots, re-hashed before training (`registry.py:294-295`);
- skops type allow-list and SHA-256 check on every load (`artifacts.py:60-74`);
- version pinning of scikit-learn and skops;
- a schema-equality check before deploy (`api/main.py:77-78`);
- verify-before-mutate on deploy (`api/main.py:665`);
- an explicit state machine with rollback always available (`registry.py:111-133`);
- atomic JSON writes through `os.replace`;
- a single training lock and restart recovery of running jobs;
- error messages sanitised (`registry.py:267-269`).

**Gaps that matter even for a demo:**

1. **D7.** The candidate disclaimer describes NHIS data. Generate it per model.
2. **Comparison design.** The candidate is compared with the deployed model on the candidate's own 80/20 split, that
   is, on the candidate's home population with the candidate's own threshold. Calibration is not computed for the
   deployed model. The AP-difference interval holds both models fixed. The UI text admits all of this
   (`web/app.js:472`), but the registry still records `test_ap` vs `deployed_test_ap` as if comparable.
3. **Concurrency assumes exactly one worker process.**
   - `_write` and `_training` are `threading.Lock` objects (`registry.py:47-48`).
   - `MODEL` and `MAN` are module globals swapped on deploy (`api/main.py:663-680`).
   - `recover_interrupted_jobs()` runs at every start-up (`api/main.py:83`); with several workers, one worker would
     mark another's running job failed.
   - Nothing enforces a single worker. It is only uvicorn's default.
4. **Governance identity.** One shared bearer token covers approving data, training, approving and deploying. History
   entries carry no actor. There is no separation of duties.

**Assessment.** For a single-user local academic demonstration, these controls are appropriate and better than
typical. The scientific meaning of "approve and deploy a candidate" is close to nil without a fixed benchmark, and the
UI says so.

**Required for a multi-user production setting** (not to be implemented now):

- **Identity and access:** per-user identity (OIDC); RBAC with separation of duties (the approver of data ≠ the
  trainer ≠ the deployer); signed, append-only audit logs with actors.
- **Shared state:** registry and job state in a transactional store (Postgres) with row locks or optimistic
  versioning; a job queue with idempotent workers and leases instead of in-memory locks; model loading from an
  immutable artifact store with signatures (e.g. Sigstore).
- **Evaluation governance:** a frozen, access-controlled benchmark scored once per candidate; limits on re-submissions.
- **Data governance:** data-use agreements, PHI scanning, retention and deletion for snapshots, and a decision on
  whether contributions are allowed at all.

### 6.3 Data and artifact integrity, provenance

| Link | final_v1 | Candidates |
| --- | --- | --- |
| Raw data → hash | `SHA256SUMS` exists but is **untracked** | n/a |
| Clean file → hash | Not recorded in the manifest | n/a |
| Cohort / snapshot → hash | `cohort_sha256` in the manifest ✔ | `snapshot_sha256` ✔ (content-addressed) |
| Code → commit | **Not recorded** (library versions only) | Not recorded |
| Artifact → hash | ✔, verified on load | ✔ |
| Evaluation → artifact | `test_run.json` lists the artifact hashes ✔ | Registry entry ✔ (mutable JSON) |
| Evidence files → hash | `evidence_sha256.json`, recorded a day after the files were written | — |

**Verdict.** Provenance from cohort to deployment is good. The chain is broken at both ends: raw files, the clean
file and the code commit are not bound to the artifact, and the evaluation is not externally attested.

**Fix (low effort):**

- commit `SHA256SUMS`;
- add `git rev-parse HEAD` and the clean-file hash to the manifest for *future* runs (final_v1 stays as it is);
- tag the commit that freezes any future protocol and artifact before running it.

### 6.4 API and security

The threat model actually in force: one trusted operator, the service bound to `127.0.0.1` (`docker-compose.yml`),
synthetic data. Against that model the controls are proportionate.

| Boundary | Current | Gap | Production requirement |
| --- | --- | --- | --- |
| Authentication | Admin routes need a bearer token (≥ 16 characters, `hmac.compare_digest`); disabled if unset | Public `POST /api/contributions` can fill the 20-slot pending queue (`MAX_PENDING`) and block legitimate submissions | AuthN on every write; rate limits; quotas per identity |
| Upload size | Content-Length check (`api/main.py:133`); `read(MAX_BYTES+1)` | **D6:** chunked requests bypass the header check; Starlette spools the whole file part to temporary storage before the handler | A framework-level request-body limit, or a limit at a reverse proxy |
| Parsing | Extension and content sniffing; zip-bomb check on the uncompressed total; PDF page cap; DOCX via ElementTree (no external entities) | No CPU or time limit on `pypdf`; ElementTree instead of `defusedxml` | Sandboxed parsing worker with time and memory limits; `defusedxml` |
| Path traversal | IDs checked with `isalnum`; Pydantic pattern; registry locations written by the server only; fixed allow-lists for figures and docs | None found | — |
| Error leakage | Uploads give safe messages; unknown exceptions return "internal error" | None found | — |
| Logging | Event names and counts only; upload content is not logged | Access log includes paths (no PII in paths) | Central logs, retention policy |
| Container | Digest-pinned base image; hash-locked wheels; non-root UID 10001; model mounted `:ro`; healthcheck | Root filesystem writable; no `cap_drop: [ALL]`, `no-new-privileges` or `read_only: true` with tmpfs; `results/` and `docs/` baked in (the `.dockerignore` selection of aggregate files was not verified by me) | Hardened runtime profile; image signing; SBOM |
| Dependencies | `uv.lock`; CI has dependency and secret scans | CI never executed (D5) | Scheduled scans; vulnerability gates |

**Do not label this platform "production-ready".** It is a well-built local research demo.

### 6.5 Tests, CI and Docker

- **Tests.** 92 pass. They cover target coding, cohort counts, leakage asserts, threshold rules including ties,
  artifact tampering, version and allow-list refusal, API validation, uploads, the lifecycle and an end-to-end run on
  synthetic data.
- **CI.** Real-data tests skip when the cohort is absent, and the CI cohort build is `continue-on-error`, so a green
  CI can mean the real-data tests never ran. Make that visible: fail if they are skipped on `main`.
- **Gaps:**
  - no test that per-year or per-band calibration reporting exists;
  - no property test for the bootstrap: a test that the O/E interval contains the Poisson interval would have caught
    D1.

### 6.6 Website as a data-science product

**Works.**

- The scope banner is on every page, and every number carries its source tag (CV / internal test / training OOF).
- Candidate and baseline are clearly separated, and the candidate panel's caveat is excellent.
- Document extraction has an explicit/inferred/ambiguous status for each field and a mandatory human review.

**Change** (these improve comprehension, not cosmetics):

1. **D8.** Replace the large per-person probability and the "× training prevalence" multiplier with:
   - the position of the answers relative to the score distribution of training adults in the same age band;
   - a sentence that the model explains about 1% of outcome variance (scaled Brier).
   Better still, show results for *profiles*, not persons. As it stands, the UI does what the model card prohibits.
2. **Performance page order:** prevalence and no-skill → AP / ROC-AUC → **scaled Brier** → calibration overall **and
   by age band and by year** → operating point vs the **fitted age + smoking model** → the proxy.
3. **Explain imbalance concretely:** "at the research threshold, about 49 of every 50 flagged adults have no reported
   history".
4. Label the uncertainty as "test-sample variability with the model held fixed" wherever intervals appear. Fix D1 on
   the site if the table is shown there.

---

## 7. What is genuinely strong

1. **Scope correction.** The project abandoned "early detection" in substance, not just in wording. The target,
   features and claims were all re-derived from what the data can support.
2. **Cohort engineering.** The target is recomputed from raw codes and asserted. The 2020 re-interview duplication was
   found and removed, with participant overlap asserted at three layers and expected counts asserted.
3. **One pipeline for CV, the final fit and serving.** Train/serve skew is structurally impossible.
4. **Nested, grouped, repeated CV**, with C chosen by a proper scoring rule and thresholds only from training-side
   out-of-fold predictions. The superseded AP rule is kept for transparency.
5. **Honest negative results.** Weighting and resampling destroy calibration without improving ranking (O/E down to
   0.014). Trees do not beat LR. The regional gain is not established. These are reported as such.
6. **Artifact safety.** skops allow-list, SHA-256, version pinning and schema-equality on deploy, all tested,
   including tampering.
7. **Self-criticism in the documents.** Post hoc decisions are labelled. Subgroup O/E ≈ 1 is called "largely
   mechanical". The limitations are specific rather than boilerplate. This would survive a hostile reviewer better than
   most published survey-ML papers.

## 8. What is weak or incomplete

1. **The headline test calibration interval is wrong** (D1).
2. **The heterogeneity analyses stop at the pooled level.** Survey-year drift was unexamined. The age-band misfit is
   "unexplained" although obvious candidate interactions exist.
3. **The estimand language is confused.** "Sample scale, not population" is contradicted by the weighted O/E of 0.98,
   while the real population issue (young adults) is under-emphasised.
4. **Incremental value is presented against a weak comparator.** Most of the gain over the proxy is the fitted
   age + smoking LR.
5. **The reduced set is not clean** of reverse causation (income, e-cigarette, cardiovascular conditions), and there
   is no strictly pre-diagnosis sensitivity set.
6. **The freeze is self-attested.** Artifacts were committed after the test. The temporal protocol and the CI are
   uncommitted.
7. **The candidate lifecycle is scientifically hollow.** It compares models on the candidate's own population, and
   the candidate disclaimer is wrong.
8. **Interpretability rests on one fit.** No per-fold coefficients exist, and per-SD one-hot odds ratios are easy to
   misread.
9. **Documentation and code are spread** across generations and audit files, and they are already drifting (D3–D5).

## 9. What is missing for professional credibility

| Area | Missing |
| --- | --- |
| Scientific | A strictly pre-diagnosis sensitivity analysis; analysis by time since diagnosis (survivorship); explicit target-population and estimand statements; acknowledgement of multi-cancer misclassification; temporal validation |
| Statistical | Correct O/E intervals; Rao–Wu rescaling; design-based variance for weighted metrics; a DuMouchel–Duncan weight check; per-year and per-band calibration reporting; per-fold coefficients; multiplicity policy for subgroups |
| Data | Committed raw checksums; per-year codebook comparison of the cancer items; clean-file hash in the manifest |
| Engineering | Executed CI; code commit in the manifest; a single-worker guard (or a documented constraint); hardened container profile; consolidated documentation |
| Governance | External attestation of freezes (a git tag, or OSF / registry pre-registration for the temporal protocol); actor identity in lifecycle history; a fixed evaluation benchmark for candidates |

---

## 10. Prioritised improvement roadmap: the 10 most valuable changes

Ranked by impact on scientific or engineering credibility, not by ease. Columns: **RT** = requires retraining of
final_v1; **ND** = requires new data; **RQ** = changes the research question.

| # | Cat. | Problem → solution | Evidence | Why it matters / benefit | Risks, trade-offs | Effort | Priority | RT | ND | RQ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | A | Wrong test O/E interval → report PSU (0.81–1.14) or exact Poisson (0.80–1.17) intervals for O/E. Add Rao–Wu rescaling to the PSU bootstrap. Add a test that the interval covers Poisson variability. | D1; `metrics.py:112-115`; `tab-test-calibration.tex` | The only headline number with a materially wrong interval, and it implies "significant" mis-calibration | None. This recomputes intervals from saved aggregates and does not re-evaluate. Document it as a correction. | Low | **1** | No | No | No |
| 2 | A | Unexamined year drift → add per-year O/E (training OOF) to the report. In the temporal protocol, pre-state the expected O/E from the trend. Commit and tag the protocol **before** any 2024–2025 scoring. | §3.5; D3; D4 | Turns the temporal validation into a real test; corrects a checklist item | Exploratory finding; label it as such | Low | **2** | No | No | No |
| 3 | A | Estimand wording → state the target population; report weighted calibration (overall, by band); run a DuMouchel–Duncan check on training rows; rewrite the disclaimer line ("conditional probabilities; selection assumed ignorable given inputs; marginal prevalence differs"). | §3.2; weighted O/E 0.979 | Removes an inaccurate limitation and exposes the real population issue (young adults, O/E 0.32) | If the check fails, the claim reverts to "sample-scale" | Low–Med | **3** | No | No | No |
| 4 | A | Comparator and confounding by consequence → add a strictly pre-diagnosis set (age, sex, race, education, ever-smoking) to a training-only CV run (new results folder). Make the **fitted age + ever-smoking LR** the headline comparator. | §3.4; §4.1 table | Gives the honest lower bound; shows what the nine extra fields buy (~1 point of workload) | Lowers the apparent contribution; that is the point | Low | **4** | No (separate exploratory run) | No | No |
| 5 | B | No untouched evaluation → run the committed temporal protocol on NHIS 2024–2025, once, under a lock. Report per year and design-correct within year. | `TEMPORAL_VALIDATION_PROTOCOL.md` | The only route to "it transports" | 2025 design change; ~265 cases give wide intervals; wording checks still pending | Medium | **5** | No | Yes (public) | No |
| 6 | C | Residual misfit → pre-specified training-only CV of `age×ever_ecigarette`, `age×smoking_ever`, and a year term (as a *candidate*, evaluated only on 2024–2025). Selection by log-loss; report band and year O/E. | §4.5; Appendix A | May fix the over-prediction for 54% of the population | Multiple-testing temptation: pre-register the 3 terms; a year term cannot extrapolate without an assumption | Medium | **6** | Candidate only, never final_v1 | No | No |
| 7 | D | Provenance and attestation → commit `SHA256SUMS`, `.github/` and the protocol; tag freezes; add the git SHA and clean-file hash to future manifests; fail CI when real-data tests skip on `main`. | §6.3; D4; D5 | Makes "evaluated once / frozen before" verifiable by a third party | Requires CDC availability in CI, or a cached data job | Low | **7** | No | No | No |
| 8 | B | Subgroup evidence → adopt the protocol in Appendix C (design-based domain estimates, ≥ 50 events for calibration, intervals, Holm for confirmatory contrasts, a structural-trade-off statement). | `subgroups_final_v1.csv`; §6 of RARE_EVENT_REPORT | Prevents both "fair" and "unfair" over-readings | Most groups will be "insufficient": report that, do not hide it | Medium | **8** | No | No | No |
| 9 | A/D | User-facing responsible use → remove the individual probability and multiplier display; show scaled Brier, age-band and year calibration and the fitted 2-variable comparator on the dashboard; per-model disclaimers. | D7, D8; `web/app.js:303-304`; `registry.py:392` | Aligns the product with its own model card | Less "impressive" demo | Low | **9** | No | No | No |
| 10 | D/E | Platform semantics → evaluate candidates only on a fixed, governed benchmark (e.g. a sealed synthetic or temporal set); record actor identity; enforce or document single-worker operation; generate disclaimers per model; harden the compose file. | §6.2, §6.4 | Makes the lifecycle demonstrate governance correctly rather than permissively | Scope creep; keep it a demo | Medium | **10** | No | No | No |

**Category E (only if this ever became a multi-user service):** the identity, RBAC, transactional registry, job
queue, signed artifacts, body limits at the proxy, sandboxed parsers, data-use agreements, PHI scanning, retention and
audit logging listed in §6.2 and §6.4. It also needs a clinical-governance decision that the current target does not
support clinical use at all, which would make most of category E moot.

**Explicitly not recommended:**

- more model families or hyperparameter search;
- SMOTE variants;
- SHAP (see §13, Q16);
- re-adding the regional variables;
- weighted fitting "because it is a survey", unless check #3 fails.

---

## 11. Research extension opportunities

**R1: Incidence or survival? Decomposing prevalent-case associations by time since diagnosis.**

| | |
| --- | --- |
| Question | Do the associations of smoking, socioeconomic status and comorbidity with a reported history differ between recent (≤ 2 years) and long-term (> 2 years) survivors? |
| Hypothesis | Socioeconomic gradients are steeper among long-term survivors (a survival effect), while smoking associations are weaker (heavy smokers die sooner). |
| Data | The existing cohort (219 / 321 timed cases) and NHIS 2024–2025. |
| Method | Design-based multinomial logistic regression (non-case / recent / long-term), with pre-specified contrasts. |
| Evaluation | Design-based confidence intervals; sensitivity to top-coding and to multi-cancer exclusion. |
| Contribution | Quantifies survivor bias in survey-based lung-cancer correlates, which is directly relevant to anyone using NHIS for this. |
| Limitations | Small counts; recall of diagnosis age; still cross-sectional. |

**R2: Why is the conditional prevalence of reported lung-cancer history rising?**

| | |
| --- | --- |
| Question | Is the +9% per year conditional increase (§3.5) explained by composition (age, smoking mix), or does it persist and coincide with the 2021 screening expansion? |
| Hypothesis | A conditional increase persists after composition adjustment and is steeper in screening-eligible ages. |
| Data | NHIS 2019–2025 (the 2025 design treated separately); published survival and incidence trends for context. |
| Method | Design-based logistic regression with a year term and year × (age 50–80 and ever-smoked) interaction; a composition vs conditional decomposition. |
| Evaluation | Pre-registered model; leave-one-year-out stability; mode sensitivity (2020). |
| Contribution | Converts a modelling nuisance (calibration drift) into an epidemiological finding. |
| Limitations | An ecological time trend with five to seven points; screening uptake is not measured individually. |

**R3: Construct validity of self-reported lung cancer in NHIS.**

| | |
| --- | --- |
| Question | How often does a reported lung-cancer history correspond to a registry- or death-record-confirmed lung cancer, and does agreement differ for multi-cancer reporters? |
| Hypothesis | Agreement is lower among respondents reporting more than one cancer. |
| Data | NCHS-linked files (National Death Index; CMS) through the NCHS Research Data Center, *where linkage exists for these survey years*. This must be confirmed: public linked-mortality releases lag the survey years. |
| Method | Agreement statistics and a misclassification-corrected re-estimation of the main associations. |
| Contribution | Quantifies the target's error, which bounds every result in this project. |
| Limitations | Restricted access and time lag; mortality linkage confirms only fatal cases. |

**R4: The information ceiling of survey-grade predictors for incident lung cancer.**

| | |
| --- | --- |
| Question | In a cohort with incident outcomes, how much discrimination and calibration is lost when PLCOm2012-type inputs (pack-years, quit-years, family history, COPD before baseline) are replaced by the NHIS-available subset? |
| Hypothesis | Restricting to NHIS-available inputs loses most of the discrimination gained beyond age and ever-smoking. |
| Data | PLCO (application through CDAS) or a comparable cohort with incident lung cancer. |
| Method | Refit both specifications with identical validation; compare AP, ROC-AUC, calibration and net reclassification at screening-relevant risk thresholds. |
| Contribution | Answers the project's original "early detection" ambition honestly: what survey data could and could not offer if the outcome were right. |
| Limitations | Different population (trial volunteers); data-access timeline. |

---

## 12. Defensible project positioning

> This project builds and evaluates a cross-sectional classifier of **self-reported lifetime lung-cancer history** in
> US household adults (NHIS 2019–2023; 139,527 adults, 570 cases), together with a reproducible engineering pipeline
> and a governed demonstration platform. Using eleven survey answers, a logistic regression ranks respondents with
> AP 0.024 against a prevalence of 0.004, and ROC-AUC 0.86 (test AP 0.025, ROC-AUC 0.87). Nearly all of this comes
> from age and ever-smoking: a two-variable model reaches AP 0.019 and ROC-AUC 0.85. The model explains about 1% of
> outcome variance (scaled Brier). Its probabilities agree with observed frequencies overall, both in the sample and
> under survey weights. They do not agree within age bands, and calibration drifts across survey years. Class
> weighting, resampling, tree ensembles and recalibration do not improve ranking, and weighting destroys calibration.
> Because cases are prevalent survivors and every predictor was reported at interview, the work characterises
> correlates of a reported diagnosis history, shaped by both incidence and survival. It does not estimate future risk,
> detect undiagnosed disease, establish causal effects or validate any screening use. Its contribution is
> methodological: a leakage-safe, grouped and nested evaluation of a rare, self-reported survey outcome; transparent
> handling of post-diagnosis predictors; honest negative results on imbalance methods; and a reproducible, integrity-
> checked artifact and serving path. External or temporal validation has not yet been performed.

---

## 13. Twenty questions a senior reviewer would ask

Each question has four parts: **Why** it matters · **Evidence** in the repository · **Unresolved** · **Answer** that is
defensible today.

1. **Your test O/E is 0.97 with interval 0.95–0.99. With 111 cases, how can it be that narrow?**
   - **Why:** a mis-stated interval invites a false conclusion of over-prediction.
   - **Evidence:** `metrics.py:112-115` (case-stratified bootstrap); `test_metrics.csv` PSU interval 0.81–1.14.
   - **Unresolved:** the report and table are not yet corrected.
   - **Answer:** "The row interval holds the case count fixed and is wrong for O/E. The design-based interval is
     0.81–1.14 (Poisson 0.80–1.17). Overall calibration is consistent with 1."

2. **Is calibration stable across survey years?**
   - **Why:** pooling can hide drift, and the protocol depends on it.
   - **Evidence:** none in the repository; this review's Appendix A.
   - **Unresolved:** design-based confirmation.
   - **Answer:** "No. Training-OOF O/E rises from 0.88 to 1.22 (trend p ≈ 0.01). We expect under-prediction in
     2024–2025 and have pre-stated it."

3. **Do your probabilities describe the NHIS sample or the US population?**
   - **Why:** this defines the estimand.
   - **Evidence:** the manifest limitation; weighted O/E 0.979 (New).
   - **Unresolved:** a DuMouchel–Duncan check.
   - **Answer:** "They are conditional probabilities. If selection is ignorable given the inputs, they hold for the
     population. Weighted O/E ≈ 0.98 supports this overall, not in young adults."

4. **What do nine extra fields buy over age plus smoking?**
   - **Why:** it is the real model contribution.
   - **Evidence:** `cv/paired.csv` (ΔAP +0.0057, 24/25 folds); `operating_summary.csv` (13.7% vs 12.5% flagged).
   - **Unresolved:** a strictly pre-diagnosis version.
   - **Answer:** "About a quarter of the AP lift and one point of workload. Most of the signal is age and smoking."

5. **Which reduced-set answers can a lung-cancer diagnosis change?**
   - **Why:** reverse causation is the main bias.
   - **Evidence:** `FEATURE_SET_NOTES`; §3.4.
   - **Unresolved:** the pre-diagnosis sensitivity set.
   - **Answer:** "Income, e-cigarette use and cardiovascular diagnoses plausibly. Only age, sex, race, education and
     ever-smoking are fixed. We state the reduced set is 'less prone', not 'pre-diagnosis'."

6. **Can you show the artifacts were frozen before the test evaluation?**
   - **Why:** credibility of the single look.
   - **Evidence:** manifest `created_utc` 09:18Z; `test_run.json` 09:26Z; first commit 09:54Z (`3411f5a`).
   - **Unresolved:** external attestation.
   - **Answer:** "Only by self-written timestamps and logs. The 8-minute gap leaves no room for iteration. Future
     evaluations will be tagged and committed first."

7. **Why are 18–49-year-olds over-predicted 2.4× when splines did not fix it?**
   - **Why:** 54% of the population.
   - **Evidence:** `experimental_v2/`; Appendix A (age × e-cigarette).
   - **Unresolved:** interaction CV.
   - **Answer:** "Not the age shape alone. Young e-cigarette users are most over-predicted (O/E 0.30), which suggests a
     misspecified e-cigarette effect. Only 14 young cases, so this is hypothesis only."

8. **Why compare with a USPSTF-like rule instead of a fitted age + smoking model?**
   - **Why:** a weak comparator inflates the apparent gain.
   - **Evidence:** both are in `tab-cv-operating.tex`.
   - **Unresolved:** which one the headline uses.
   - **Answer:** "The proxy is an external anchor. The fitted two-variable model is the scientific comparator, and it
     gets almost the same workload."

9. **Why a random rather than a year-based split?**
   - **Why:** different questions.
   - **Evidence:** midterm split; protocol.
   - **Unresolved:** the temporal run.
   - **Answer:** "The random split tests internal validity. Transport is tested on untouched 2024–2025 data, not by
     re-splitting the protected test set."

10. **Did any data-dependent decision use test rows?**
    - **Why:** adaptive leakage.
    - **Evidence:** `modelling.py:105-111`; `supplementary_analysis.py:338`; `posthoc_checks.py`.
    - **Unresolved:** none material.
    - **Answer:** "Descriptive midterm statistics and one post hoc slope interval. No model, feature, threshold or
      setting was chosen from them."

11. **XGBoost was never tuned in final_v1. Is "no better" fair?**
    - **Why:** an under-tuned comparator.
    - **Evidence:** `config.XGB_PARAMS`; historical E2 nested tuning.
    - **Unresolved:** none needed.
    - **Answer:** "Tuned trees on 37 features (E2) also matched LR. The default is a sensitivity check, not a
      contender."

12. **The regional ablation wins 19 of 25 folds. Why not adopt it?**
    - **Why:** possible lost signal.
    - **Evidence:** `paired_nadeau_bengio.csv` (−0.0009 to +0.0033).
    - **Unresolved:** decomposition into year and region.
    - **Answer:** "Folds are not independent. The corrected interval spans 0, the variables are ecological region-year
      constants, and they may simply absorb the year drift."

13. **Why trust a Nadeau–Bengio interval for repeated 5-fold CV?**
    - **Why:** its assumptions.
    - **Evidence:** `rare_event_study.py:340-358`.
    - **Unresolved:** the correlation is not estimated.
    - **Answer:** "It is an approximate, widely used correction. We use it to *avoid* claiming differences, not to
      establish them."

14. **Recall is 0.43 for high-income adults vs 0.71 for low-income. Is that unfair?**
    - **Why:** fairness claims.
    - **Evidence:** `subgroups_final_v1.csv`. The Wilson intervals do not overlap (0.35–0.52 vs 0.62–0.78).
      Precision is about 0.02 in both groups.
    - **Unresolved:** design-based intervals; multiplicity.
    - **Answer:** "Real, and structurally expected. A single threshold on a calibrated score gives equal precision and
      unequal recall when base rates differ (0.26% vs 0.61%). No decision is made with it, so we report it and make no
      fairness claim."

15. **What does a PSU bootstrap of an unweighted metric estimate?**
    - **Why:** estimand coherence.
    - **Evidence:** `final._ci`.
    - **Unresolved:** Rao–Wu rescaling; weighted metrics.
    - **Answer:** "The test-sample variability of a sample-defined metric under the design's clustering. It
      understates the variance slightly and says nothing about the population metric."

16. **ROC-AUC is 0.86. Why do you say the model is weak?**
    - **Why:** to prevent over-reading.
    - **Evidence:** scaled Brier 0.0098 (CV) and 0.011 (test); age alone gives 0.79; within-band ROC-AUC 0.69–0.83.
    - **Unresolved:** none.
    - **Answer:** "Ranking across ages is easy. Information about individuals is about 1% of outcome variance. SHAP
      would only re-describe an additive LR, whose coefficient × value contributions are already exact."

17. **Could "lung cancer" include metastases from other primaries?**
    - **Why:** target validity.
    - **Evidence:** 37% of cases report more than one cancer.
    - **Unresolved:** linkage.
    - **Answer:** "Yes, plausibly. A sensitivity analysis excluding multi-cancer cases is planned (S3); only linkage
      can quantify it."

18. **Why can a candidate trained on 500 uploaded rows replace a model from 111,565 NHIS adults?**
    - **Why:** governance meaning.
    - **Evidence:** `registry.py:301-339`; `web/app.js:472`.
    - **Unresolved:** a fixed benchmark.
    - **Answer:** "Technically it can, after explicit human approval. Scientifically the comparison is on the
      candidate's own data and means little. The lifecycle demonstrates control flow, not validation."

19. **What happens with `uvicorn --workers 4`?**
    - **Why:** hidden assumptions.
    - **Evidence:** `registry.py:47-48`; `api/main.py:82-83, 663`.
    - **Unresolved:** a guard.
    - **Answer:** "Locks, deployed-model state and restart recovery assume one process. Several workers would race and
      diverge. This is documented as a single-process demo."

20. **If NHIS 2024–2025 gives O/E 1.3, will you recalibrate final_v1?**
    - **Why:** it tests pre-specification.
    - **Evidence:** protocol §5.
    - **Unresolved:** an expected value stated in advance.
    - **Answer:** "No. final_v1 is reported as is. A recalibration fitted on 2024 and assessed on 2025 is a separately
      labelled secondary analysis, exactly as pre-specified."

---

## Appendix A. New diagnostics produced by this review (training rows only, nothing written)

Inputs: `results/final_v1/cv/oof_all.csv.gz` (`logreg_reduced_rep0`, training OOF) joined with the **training rows**
of `data/processed/cohort.csv.gz`. Computed in memory with pandas and statsmodels; no file was written.

**Age band × ever-smoking, O/E** (observed / expected):

| Age band | Ever-smoked | Never-smoked |
| --- | --- | --- |
| 18–49 | 0.43 (11 / 25.7) | 0.40 (3 / 7.4) |
| 50–64 | 1.05 | 1.42 (21 / 14.8) |
| 65–74 | 1.24 (134 / 108) | 0.88 |
| 75–85 | 0.91 | 0.99 |

**Age band × ever e-cigarette, O/E** (observed / expected):

| Age band | Users | Non-users |
| --- | --- | --- |
| 18–49 | 0.30 (5 / 16.7) | 0.55 (9 / 16.4) |
| 50–64 | 0.94 | 1.19 |
| 65–74 | 1.53 (34 / 22.2) | 1.10 |
| 75–85 | 1.28 (11 / 8.6) | 0.92 |

**Year.** O/E and Poisson intervals as in §3.5. GLM `y ~ 1 + (year − 2021)` with offset logit(p): slope 0.083
(SE 0.033, p = 0.011).

**Weighted calibration.** Σw·y / Σw·p = 0.979. Weighted prevalence 0.308%; weighted mean p 0.315%.

| Age band | Weighted O/E | Population share | Sample share |
| --- | --- | --- | --- |
| 18–49 | 0.32 | 53.6% | 43.6% |
| 50–64 | 1.11 | 24.4% | 25.4% |
| 65–74 | 1.18 | 13.0% | 17.5% |
| 75–85 | 0.95 | 8.8% | 13.2% |

**Design.** 52 strata; pseudo-PSUs per stratum 5–20 (training rows); Kish design effect 1.56; effective cases ≈ 330.

**Test O/E exact Poisson interval** (from aggregates in `test_metrics.csv`: cases and n × mean_p):

| Subset | Observed / expected | Poisson 95% |
| --- | --- | --- |
| All | 111 / 114.4 | 0.80–1.17 |
| Recent | 40 / 113.2 | 0.25–0.48 |

## Appendix B. Sensitivity-analysis plan (ranked by scientific value × feasibility)

Every analysis runs on **training rows only**, on the final_v1 folds (5 × 5, grouped), writes to a new results
folder, and never refits or overwrites final_v1. Confirmatory use requires pre-registration of the comparison and is
evaluated only on 2024–2025.

| Rank | Analysis | Scientific question | Split | Metric | Interpretation |
| --- | --- | --- | --- | --- | --- |
| S1 | Strictly pre-diagnosis set (age, sex, race, education, ever-smoking) | What is identifiable from answers a diagnosis cannot change? | final_v1 CV folds | AP, log-loss, slope, workload at recall 0.60 | The honest lower bound; the gap to reduced = reverse-causation-prone contribution (upper bound) |
| S2 | Per-year and leave-one-year-out | Is any year anomalous (2020 mode)? Is there a trend? | CV OOF by year; leave-one-year-out within training rows | O/E and intercept per year; AP per year (descriptive) | Drift implies intercept updating; an anomalous year implies a mode effect |
| S3 | Exclude multi-cancer cases (and, separately, cases > 10 years after diagnosis) | Is misclassification or long survivorship driving the associations? | CV, cases removed (never relabelled) | AP, coefficients, band O/E | Large change implies a fragile construct |
| S4 | Weighted fit vs unweighted (DuMouchel–Duncan) | Is selection ignorable given X? | CV | Coefficient differences; weighted O/E | No difference supports the conditional-population interpretation |
| S5 | Without income / e-cigarette / cardiovascular fields (one at a time) | Which reverse-causation-prone fields carry signal? | CV | ΔAP, Δlog-loss (NB intervals) | Small deltas mean these fields are not needed |
| S6 | Pre-specified interactions: age × e-cigarette, age × ever-smoking | Does the interaction explain the band misfit? | CV, log-loss selection | Band O/E, log-loss | Fixes the misfit means a candidate for temporal evaluation |
| S7 | Complete-case (drop Unknown) vs Unknown-category | Does missing-data handling matter? | CV | AP, coefficients | Expected small (low missingness) |
| S8 | Regional decomposition (year dummies vs region dummies vs context variables) | Is the +0.0012 regional effect year drift? | CV | ΔAP, Δlog-loss | If year dummies reproduce it, the context variables carry nothing |
| S9 | Calibration method (none / sigmoid / isotonic) for the LR | Does post hoc calibration help an already-calibrated LR? | Nested CV | Slope, band O/E | Expected no; isotonic adds variance |
| S10 | Threshold rules (recall 0.5 / 0.6 / 0.7; matched workload) | How sensitive are the operating claims? | Existing sweep (`threshold_sweep_final_v1.csv`) | Precision and recall curve | Already largely answered |
| S11 | Seed sensitivity beyond five repetitions | Are conclusions seed-robust? | 20 repetitions | SD of the repetition means | Already small (0.0011); low priority |

## Appendix C. Responsible subgroup-evaluation protocol

1. **Pre-specify the groups:** sex, race/ethnicity, income, age band, ever-smoking, and survey year. Name confirmatory
   contrasts in advance, and treat everything else as descriptive.
2. **Minimum events:**
   - < 20 cases: report counts only ("insufficient");
   - 20–49 cases: report recall and precision with intervals; no slope;
   - ≥ 50 cases: also O/E;
   - ≥ 100 cases: also the calibration slope.
3. **Estimation:** report the sample (unweighted) and the population (design-weighted, domain estimation with
   design-based variance: Taylor linearisation or Rao–Wu bootstrap). Do not pool strata across survey designs.
4. **Uncertainty:** every metric with an interval; Holm adjustment for the confirmatory contrasts only.
5. **Interpretation rules:**
   - Within-group O/E for model inputs is near 1 by construction.
   - Recall differences at a single threshold follow from base-rate differences when the model is calibrated within
     groups. State this trade-off; do not call it bias without a decision context.
   - Lifetime-history outcomes encode access to diagnosis and survival.
6. **Wording:** no "fair" or "unfair" claims. Use "performance differs / does not detectably differ, with these
   intervals".

## Appendix D. Responsible-use boundaries (text for the model card, website and report)

> **Permitted:** academic teaching and research on (a) correlates of a *reported* lung-cancer history in NHIS adults,
> (b) evaluation methodology for rare, self-reported survey outcomes, (c) ML engineering and governance practice,
> using synthetic inputs in the demo.
> **Prohibited:** diagnosis or triage; screening recommendations or eligibility; treatment decisions; statements about
> an individual's current or future cancer risk; insurance, employment, credit or other decisions about people;
> targeting or ranking demographic groups; causal claims about any input; use outside US household adults 2019–2023
> without new validation.
> **Why:** the outcome is a prevalent survivor's self-report; the inputs were reported after most diagnoses; the model
> explains about 1% of outcome variance; there is no external validation.

Placement:

- the model card's first table;
- the website banner (present) **and** next to every score;
- the report title page (present) and the conclusion;
- the API description (present) and every response's `disclaimer` (present, but make it per-model: D7).

## Appendix E. Standards: what applies, and when

| Standard | Applies now | Only for clinical prediction | Only for survey analysis | Only for a production service |
| --- | --- | --- | --- | --- |
| TRIPOD+AI (Collins et al., BMJ 2024) | As a transparency checklist (the repository's self-assessment exists: `REPORTING_CHECKLIST.md`) | Items on clinical context, intended users and decision thresholds | — | — |
| PROBAST+AI (Moons et al., 2025) | Risk-of-bias lens: the outcome and predictor timing domains rate **high** for any incidence or screening use | Full applicability assessment | — | — |
| STROBE (cross-sectional) | For the descriptive and EDA part: the sampling strategy must be reflected in the analysis (design-based estimates) | — | Yes | — |
| Calibration literature (Van Calster et al. 2019; Steyerberg) | Report calibration-in-the-large, slope, by subgroup and over time | Clinical calibration targets | — | — |
| Nadeau & Bengio (2003); Bouckaert & Frank (2004) | Corrected repeated-CV comparisons (used) | — | — | — |
| Rao & Wu (1988) bootstrap; DuMouchel & Duncan (1983) | Variance and weight checks | — | Yes | — |
| Leakage taxonomy (Kapoor & Narayanan, Patterns 2023) | Checklist for the risk register | — | — | — |
| Model cards (Mitchell et al. 2019) | Used | — | — | Maintained per version |
| NIST AI RMF / ISO/IEC 42001 | — | — | — | Governance, if ever deployed |

This review does not claim compliance with any of these; compliance requires item-by-item verification. The
CDC/NCHS weighting and variance guidance quoted here is as cited in the repository's code (`data.py:86-89`). I did not
re-read the CDC documents for this review.
