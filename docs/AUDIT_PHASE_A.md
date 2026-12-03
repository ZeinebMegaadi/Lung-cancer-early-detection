# Phase A audit: repository, methodology and modelling evidence

Date: 2026-12-03. Scope: whole repository, with emphasis on the uncommitted modelling work (`scripts/modelling.py`,
`scripts/demo_model.py`, `app.py`, `results/modelling/`, `models/`). Nothing in the repository was changed except this
file. The test split was **not** loaded for modelling or diagnostics.

New evidence in this audit came from three scratch diagnostics on **training rows only**. They used the existing
grouped 5-fold split (seed 42), the existing `modelling.make()` pipelines, and default settings, with no tuning. The
scripts are outside the repo; their results are reproduced in the tables below.

---

## 0. Summary

1. **The engineering of E1–E3 is largely correct.** Population correction, participant-level separation, fold-local
   preprocessing, nested tuning and inner-only threshold selection are all implemented correctly and asserted in code.
   Every saved metric recomputes exactly from the saved predictions.
2. **The weak and "contradictory" numbers are not bugs in the CV engine.** They have three identifiable causes:
   - Class weighting puts the scores of different fold models on different scales, so pooled metrics are invalid (H1).
   - Class weighting and undersampling turn probabilities into arbitrary scores (H2).
   - The data contain limited pre-diagnosis signal (C2).
3. **Hyperparameter tuning is not the bottleneck.** Tuned models do not beat defaults, and the three model families
   are statistically indistinguishable (H3).
4. **The target cannot support early-detection or future-risk claims (C1).** The target is a lifetime history held
   by prevalent survivors.
5. **About half of the model's lift above the age/smoking baseline comes from features that may be consequences of
   the diagnosis (C2).** Without those features, AP falls from 0.048 to 0.026 and ROC-AUC from 0.90 to 0.86. The
   current headline numbers are therefore an upper bound.
6. **The regional features add nothing measurable** (AP 0.0476 → 0.0474 without them). They also make inference
   depend on a 2019–2023 region × year lookup table (H4).
7. **The repository is not deployment-ready.** It has no locked final model and no automated tests. Encoding logic
   is duplicated between training and inference. There is no API or container. All modelling work is uncommitted.

---

## 1. Verified facts (what is correct)

| Check | Result | Evidence |
|---|---|---|
| Modelling population | 139,527 rows, 570 cases | `load()` asserts it every run |
| Train / final test | 111,565 / 459 cases; 27,962 / 111 cases | same |
| 2020 re-interviews (CDC `adultlong20`) | 10,415 in raw data, 10,401 after the unknown-target removal; the 2020 rows are dropped and the 2019 rows kept | `survey_design()`, `load()` |
| Train/test participant overlap | 0 | `smoke()` assertion |
| Duplicate participants | 0 identifiable | `participant.is_unique` |
| Fold grouping | every participant in exactly one fold | `smoke()`, `e2()` assertions |
| Fitted preprocessing | median imputer and scaler fitted inside each fold's pipeline | `make()`; checked against an enriched sample in `smoke()` |
| Class ratio for weighting | counted on each fit's own rows | `PosWeight`; checked in `smoke()` |
| Nested CV | inner folds partition outer-train only; no outer-validation row ever enters an inner fit | `e2()` assertions |
| Threshold selection | chosen on inner out-of-fold predictions; applied once to outer validation | `e3()` assertions |
| Feature selection (midterm rules 1–4) | unsupervised: correlation, VIF and near-constancy, with no target information | `build_clean_dataset.select_features` |
| Saved metrics vs saved predictions | E1 fold AP, E1 pooled AP, E2 outer AP and ROC-AUC: max abs difference **0.0** | recomputed in this audit |
| E3 confusion counts | match `e3_fold_metrics.csv` and `e3_summary.csv` exactly | `e3_confusion()` assertions |
| Final test set | never used by `modelling.py` (only counted in `smoke()`); descriptive inspection during the midterm is documented | code; `DESIGN_NOTES["test_set"]` |

This is careful work. The problems below are mostly about **what the data can support and how results are
summarised**, not about leakage in the CV engine.

---

## 2. Findings ranked by severity

### Critical: limits what the project can claim

#### C1. The target measures lifetime history, not incident diagnosis. Early-detection claims are unsupported.

The target is `CANEV_A == 1 & LUNGCAN_A == 1`: ever told by a doctor that one had lung cancer. Evidence that the cases
are prevalent survivors, using the raw `LUNGAGETC_A` (age at lung-cancer diagnosis), which the pipeline never used:

| Years from diagnosis to interview (547 of 570 cases with a known age at diagnosis) | Value |
|---|---|
| Median | 3 |
| 25th / 75th / 90th percentile | 1 / 8 / 15 |
| Diagnosed ≤ 1 year before interview | 138 cases |
| Diagnosed ≤ 2 years before interview | 219 cases |
| Diagnosed ≤ 5 years before interview | 332 cases |
| Report more than one cancer (`NUMCAN_A > 1`) | 209 cases |

Consequences:

- **Survivor bias.** Lung cancer has low 5-year survival, so long-term survivors (mostly early-stage, resected) are
  over-represented. Adults who died before the interview are missing from the data.
- **Features describe the person after diagnosis**, often years after.
- **"Age" is age at interview, not age at diagnosis.** It is a median of 3 years later.
- **Label noise.** Self-reported "lung cancer" in adults with several cancers may include metastases.

The project's own documents (app, modelling docstring, findings summary) already say "not early detection". The
repository name, README title and research framing still say "early detection". **Recommendation (needs your
approval): reframe the work as *cross-sectional identification of adults reporting a lung-cancer history, and a
risk-factor profile of that group*.** Present early detection only as motivation and as future work that would need
prospective data.

#### C2. About half of the model's lift above age and smoking comes from features that may follow the diagnosis.

Ablation on training rows: same 5 grouped folds, default unweighted models, fold-mean metrics.

| Feature set | n | LR AP | LR ROC-AUC | XGB AP | XGB ROC-AUC |
|---|---|---|---|---|---|
| prevalence (no-skill AP) | — | 0.0041 | 0.50 | | |
| age only | 1 | 0.0115 | 0.793 | 0.0110 | 0.782 |
| age + ever-smoker + smoking unknown (`rule_inputs`) | 3 | 0.0189 | 0.846 | 0.0183 | 0.836 |
| no reverse-causation features, no regional | 24 | 0.0243 | 0.857 | 0.0246 | 0.850 |
| **no reverse-causation features** (`no_reverse_causation`) | 27 | **0.0263** | **0.859** | 0.0212 | 0.846 |
| Current/Former collapsed to ever-smoker | 36 | 0.0459 | 0.899 | 0.0394 | 0.891 |
| no regional | 34 | 0.0474 | 0.897 | 0.0484 | 0.889 |
| **all (current primary)** | 37 | **0.0476** | **0.898** | 0.0460 | 0.888 |

Leave-one-group-out from `all` (logistic regression, fold-mean AP; 0.0476 with nothing removed):

| Group removed | AP | Change |
|---|---|---|
| COPD | 0.0390 | −0.0086 |
| self-rated general health | 0.0410 | −0.0066 |
| BMI category | 0.0470 | −0.0006 |
| education + income | 0.0472 | −0.0004 |
| regional (PM2.5, smoking rate, incidence) | 0.0474 | −0.0002 |
| asthma, hypertension, heart disease, diabetes | 0.0500 | +0.0024 |

Direct evidence of reverse causation in smoking status: among former-smoker cases with known quit timing and age at
diagnosis (2020 and 2022 only, n = 121), **40 (33%) quit at or after the age at diagnosis**. A diagnosis moves people
from Current to Former smoking. Ever-smoking is unaffected.

COPD and poor self-rated health are both genuine risk markers and common consequences of lung cancer and its
work-up (spirometry, CT, surgery). NHIS has no date of COPD diagnosis, so the two cannot be separated. **The
defensible statement is a range.** Using only plausibly pre-diagnosis features, the model reaches AP ≈ 0.026 (6×
prevalence) and ROC-AUC ≈ 0.86. Adding possibly post-diagnosis features raises this to AP ≈ 0.048 and ROC-AUC ≈ 0.90.
The current headline ("AP ≈ 0.05, 12× chance; 64% fewer false positives than the USPSTF proxy at matched recall") is
the upper end of that range.

### High: makes results misleading or unusable

#### H1. Pooled E2 metrics are invalid. This explains the "contradictory" numbers.

`e2_model_summary.csv` reports, for each model, a fold-mean outer AP next to a "pooled" outer AP:

| Model | Fold-mean outer AP | Pooled outer AP |
|---|---|---|
| LR | 0.047 | 0.027 |
| XGB | 0.051 | 0.025 |

Each outer fold selected its own configuration, including the class-weight `power`. Mean predicted probability per
outer fold:

| | fold 0 | fold 1 | fold 2 | fold 3 | fold 4 |
|---|---|---|---|---|---|
| LR | 0.0041 | 0.0040 | **0.0457** | 0.0042 | 0.0043 |
| XGB | 0.0041 | 0.0040 | 0.0040 | 0.0042 | **0.0442** |

One fold per model has power 0.5, so its scores are on a 10× scale. Pooling then ranks that fold's negatives above
the other folds' positives. The same cause explains why XGBoost's 60%-recall thresholds range from 0.010 to 0.140
across folds. **Fold-level outer metrics are the valid summary. The pooled E2 column should not be reported.** The
column is labelled "secondary", but it still shows up in comparisons.

#### H2. Class weighting and undersampling destroy probability meaning and do not improve ranking.

Calibration of E1 out-of-fold predictions (fixed configuration per variant):

| Variant | Mean predicted p | Observed prevalence | Observed / expected | Brier |
|---|---|---|---|---|
| LR unweighted | 0.0041 | 0.0041 | 0.99 | 0.00402 |
| XGB unweighted | 0.0041 | 0.0041 | 1.01 | 0.00404 |
| LR balanced | 0.240 | 0.0041 | 0.02 | 0.129 |
| BRF (1:1 undersampling) | 0.224 | 0.0041 | 0.02 | 0.098 |

Unweighted LR and XGB also track the observed rate decile by decile; top decile: predicted 0.028, observed 0.028.
Weighted variants are never better at ranking: in E1, the unweighted or moderate variant beats the balanced one for
every family.

The "BRF flags 16% at threshold 0.5" and "LR flags nobody at 0.5" results compare a resampled score with a
probability. They are artifacts of the scale, not findings. **Recommendation: drop class weighting and undersampling
from the primary pipeline, use unweighted models, and select thresholds explicitly.** This also removes the cause of
H1.

#### H3. No model family wins, and tuning does not help. The test set cannot settle the question either.

| Model | E2 tuned outer AP (mean ± SD) | E1 default AP (same folds) |
|---|---|---|
| LR | 0.047 ± 0.011 | 0.048 |
| BRF | 0.047 ± 0.016 | 0.051 |
| XGB | 0.051 ± 0.014 | 0.046 |

- Paired differences are at most 0.0045 AP, against a fold SD of 0.011–0.016.
- The tuning run spent 12,462 CPU-seconds on LR alone and got nothing back.
- With 111 test cases, a single test AP will carry roughly ±0.02–0.03 of 95% uncertainty, larger than any gap
  between models.

**Consequence: the final model must be chosen by a pre-specified rule (parsimony, calibration, interpretability),
not by a score.** Unweighted L2 logistic regression is the defensible choice. XGBoost can serve as a non-linear
sensitivity check.

#### H4. There is no deployable model, and the inference path has structural problems.

- `models/demo_logreg.joblib` is labelled a demonstration model. No locked final model or threshold exists.
- One-hot encoding is implemented twice: `build_clean_dataset.encode_and_fill` for training data and
  `demo_model.encode` for app inputs. `validate()` proves the two agree on today's data, but any future change must
  be made twice.
- **Inference needs `region` + `year` ∈ 2019–2023** to look up the regional features. A record from 2025 cannot be
  scored honestly, and the features carry no measurable signal (C2 table).
- The app's age input is age at interview, from a population where cases were interviewed after diagnosis (C1).
  This is a framing problem for any "risk score" interface.

### Medium: weakens interpretation; fix by changing how results are reported

| # | Finding | Consequence / fix |
|---|---|---|
| M1 | The USPSTF-proxy "AP 0.009 / ROC-AUC 0.70" is computed from a **binary** score: one operating point, not a ranking. | Comparing it with continuous-score AP is not like for like. Lead with the matched-operating-point comparison (E3: same recall, flagged % and FP counts). Report the proxy as a point on the PR/ROC plane. |
| M2 | Bootstrap CIs resample pooled out-of-fold rows with fold models held fixed and ignore PSU clustering; E1's pooled bootstrap pools fold models. | Documented as "too narrow". Use the fold-level spread as the primary uncertainty; never present the CIs as significance tests. |
| M3 | Family shortlist (E1) and nested tuning (E2) used the same training rows. | Documented. Small practical impact because the families are equivalent (H3). |
| M4 | The Brier score is uninformative at 0.41% prevalence: model 0.00402 vs no-skill 0.00411. | Report the scaled Brier score (skill), calibration by risk decile, observed/expected ratio and calibration slope instead. |
| M5 | The E3 recall target (0.60) was set from the proxy's recall on **all** training rows, which include outer-validation labels. | A design constant, not a fitted value. Minor; document it. |
| M6 | The E3 convergence policy was adopted after E2's outer results were seen. The swap itself uses inner information only, and the original version is kept as a sensitivity analysis. | Acceptable. Document it as post hoc. |
| M7 | Unknown COPD, asthma, hypertension, heart disease and diabetes answers (< 0.25% each) are coded as "No", because their unknown flags were dropped as near-constant. | Negligible effect. State it in the inference schema. |
| M8 | Prevalence rises from 0.35% (2019) to 0.49% (2023). The regional features take 20 region × year values and can act as year/region fixed effects. | The no-2020 sensitivity exists. Dropping the regional features removes the issue. |
| M9 | Only 2019↔2020 participants can be linked; the same person appearing in other years is undetectable. | Expected to be rare (independent annual samples). Document it. |
| M10 | The survey design (strata, PSU) is not used in CV or uncertainty. Weighted metrics use pooled weights only. | Correctly labelled as a sensitivity analysis. Keep that wording. |

### Low: engineering, consistency, documentation

| # | Finding |
|---|---|
| L1 | **Documentation contradictions:** <br>• `README.md` says "no predictive model is trained" and quotes 149,928 adults / 619 cases (midterm population), while modelling uses 139,527 / 570. <br>• `app.py` "Status" says E3 has not run and the convergence policy is "not yet implemented"; both are done in `modelling.py e3`. <br>• The `modelling.py` docstring promises model files in `models/`, which it never writes. <br>• `modelling_findings_summary.html` calls the outer folds "held-out data". |
| L2 | **All modelling work is uncommitted:** `modelling.py`, `demo_model.py`, `app.py`, `results/modelling/` and `docs/` additions. `CHANGES_PLAN.md` (untracked) is the stale midterm plan and still refers to `reports/`. |
| L3 | `modelling.py` is a 1,338-line monolith that mixes data loading, survey design, models, the CV engine, figures and five experiment commands. There is no package and no pytest suite: `smoke()` and `demo_model.py validate` are good checks but are not run automatically. `run_all.py` stops before modelling. |
| L4 | `data/clean/nhis_lung_cancer_model_ready_scaled.csv` was scaled with statistics from the pre-correction training rows. Modelling does not use it, but anyone who does would leak scaling statistics across folds. |
| L5 | `requirements.txt` gives version ranges with no lock. There is no Dockerfile and no API. Inference depends on `data/clean/regional_context.csv` and on `scripts/` being importable. |
| L6 | Logged convergence warnings (24 LR configurations, all `saga` / elastic net) are recorded, not hidden. This is good practice; keep it. |

### Missing tests

None of the following are covered by an automated pytest suite. Some are asserted inside `smoke()`, `e2()`, `e3()`
or `validate()`, but only when someone runs those commands by hand:

- target construction from the raw codes;
- re-interview removal;
- train/test participant separation;
- fold-local fitting;
- encoder parity between training and inference;
- serialisation round-trip;
- probability validity;
- metric functions on known cases;
- threshold-selection edge cases (ties, no threshold reaching the target recall);
- reproducibility with a fixed seed.

---

## 3. Why performance is modest: diagnosis

| Hypothesis | Verdict | Evidence |
|---|---|---|
| Weak signal in the features | **Yes, the main cause** | Age alone reaches ROC-AUC 0.79 and age + smoking 0.85; pre-diagnosis-plausible features add little beyond that (AP 0.019 → 0.026). |
| Target noisy or misaligned with the task | **Yes** | Prevalent survivors, years after diagnosis; self-report; multiple cancers (C1). |
| Features adding noise | Slightly | The 4 non-respiratory conditions lower AP slightly; the regional features are neutral. |
| Overfitting | No | Tuned ≈ default; the regularisation strength barely matters. |
| Underfitting | No | XGBoost with interactions does not beat LR. |
| Preprocessing inappropriate | No | Simple, fold-local and correct. |
| Class weighting / resampling | **Hurts** | Destroys calibration, no ranking gain (H2). |
| Algorithm choice | Irrelevant | LR ≈ BRF ≈ XGB (H3). |
| Poor calibration | Only for the weighted variants | Unweighted LR and XGB have O/E ≈ 1 (H2). |
| Fold variability | **Large** | AP coefficient of variation 25–35% across folds, with about 92 cases per fold. |
| Metrics unsuitable | Partly | Accuracy is not used (good). Pooled E2 AP (H1), binary-rule AP (M1) and the raw Brier score (M4) mislead. |

**Bottom line:** with this target and these survey items, a model can rank adults reporting a lung-cancer history
moderately well, mostly through age, smoking, COPD and self-rated health. More compute or more model families will
not change that. The honest improvement is in **framing, feature validity, simplification and reporting**.

---

## 4. Direction for Phase B (to be detailed after your decisions)

1. **Framing:** cross-sectional identification and risk profiling, not early detection (C1).
2. **Two pre-specified feature sets, reported side by side:**
   - *pre-diagnosis-plausible*: age, sex, race/ethnicity, education, income, ever-smoker + unknown flag, e-cigarette,
     asthma, hypertension, heart disease, diabetes;
   - *full*: adds COPD, self-rated health, BMI and Current/Former.
   - The gap between them is reported as the reverse-causation sensitivity. The regional features are dropped from
     both, with the reason documented.
3. **One simple, pre-specified model:**
   - Primary: unweighted L2 logistic regression with C fixed by inner CV. No class weighting.
   - Sensitivity: unweighted XGBoost with E1 default settings.
   - No family search. Repeated grouped CV (e.g. 5 × 5) on training rows for fold-level estimates and spread.
4. **Evaluation:**
   - fold-level AP and ROC-AUC with their spread;
   - calibration by decile, O/E ratio, calibration slope and scaled Brier;
   - confusion counts at operating points chosen on training-side predictions (matched proxy recall, matched proxy
     workload);
   - the proxy compared at matched operating points only;
   - survey-weighted metrics as a labelled sensitivity.
5. **Case-definition sensitivity (target unchanged for the primary analysis):** cases diagnosed ≤ 2 years before
   interview (219 cases) against all non-cases. This shows how much the results depend on long-term survivors.
6. **Freeze, then evaluate the final test set once.** Fit on all 111,565 training rows, pick the threshold from
   training out-of-fold predictions, and evaluate on the 27,962 test rows a single time. Report the result with its
   uncertainty.
7. **Engineering:**
   - a small `src/` package: data, features, model, evaluate;
   - one sklearn `Pipeline` that encodes raw categorical fields itself, so training and inference share the code;
   - a `train` and a `predict` entry point;
   - a versioned model card / config;
   - a pytest suite covering the tests listed above;
   - FastAPI (`/health`, `/predict`) and a Dockerfile;
   - E1–E3 files frozen under `results/modelling/` and new runs written to a new versioned folder.

## 5. Decisions needed from you before Phase B

| # | Decision | Recommendation |
|---|---|---|
| D1 | Reframe the research claim from "early detection" to "cross-sectional identification / risk profile of adults reporting a lung-cancer history". | Yes |
| D2 | Primary feature set: (a) keep `all`, with pre-diagnosis-plausible as a sensitivity; or (b) make pre-diagnosis-plausible primary, with `all` as a sensitivity. | (b): it is the only set whose interpretation survives reverse causation |
| D3 | Drop the three regional features from the modelling feature sets; they stay in the EDA. | Yes |
| D4 | Add the "diagnosed ≤ 2 years before interview" case definition as a sensitivity analysis (primary target unchanged). | Yes |
| D5 | Deployment surface: FastAPI + Docker (replacing or alongside the Streamlit demo). | FastAPI + Docker; keep Streamlit as the presentation demo, reading the same artifact |
