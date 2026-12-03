# Phase B: final implementation plan

Date: 2026-12-03. Written after reading `docs/AUDIT_PHASE_A.md` in full and checking its claims against the repository.
Nothing in this phase changed existing files.

## 1. Current state (verified)

| Item | State |
|---|---|
| Midterm pipeline | `run_all.py` → `scripts/download_data.py`, `build_regional_data.py`, `build_clean_dataset.py`, `eda_analysis.py`, `feature_extraction_pca.py`, `supplementary_analysis.py`; LaTeX midterm report in `report/` |
| Modelling (uncommitted) | `scripts/modelling.py` (1,338 lines: data, survey design, models, CV engine, figures, E1/E2/E3) |
| E1 | done: `results/modelling/model_comparison.csv` etc. Numbers in the brief match the files (BRF 0.0513 ± 0.0181, LR 0.0476 ± 0.0114, ...) |
| E2 | done: 915 fits, 1,090 s, 0 failed fits, 24 tuning rows (model × outer fold × config) with convergence warnings |
| E3 | **done and validated**: thresholds, LR fold-2 correction (config 18 → 12, config 18 kept as a sensitivity analysis), confusion matrices checked against the saved fold metrics |
| Demo | `scripts/demo_model.py` + `app.py`: a second, separate one-hot encoder (audit H4); `models/demo_logreg.joblib` |
| Tests / API / Docker | none |
| Environment | Python 3.13.12, sklearn 1.9.1, xgboost 3.4.1, pandas 3.1.0, numpy 2.5.4; MiKTeX present; Docker 29.1.5 (daemon must be started) |

The audit's claims checked here: population counts (asserted in `modelling.load()`), the E1/E2 numbers, E3 status,
duplicated encoding (`build_clean_dataset.encode_and_fill` vs `demo_model.encode`), no tests/API/container.

## 2. Preserve (read-only)

`scripts/modelling.py`, `results/modelling/**` (E1–E3), `scripts/demo_model.py`, `models/demo_logreg.*`, the midterm
pipeline, `report/` (midterm LaTeX report), `data/raw`, `data/clean`, `docs/AUDIT_PHASE_A.md`. New work goes to new,
versioned locations.

## 3. Decisions taken within the approved direction

| # | Decision | Reason |
|---|---|---|
| P1 | Input data for the new pipeline = the readable clean file (`data/clean/nhis_lung_cancer_clean.csv`) + split labels from the model-ready file + survey design and `LUNGAGETC_A` from the raw NHIS files → `data/processed/cohort.csv.gz` | One-hot encoding moves *inside* the fitted sklearn pipeline, so training and inference share it. The cohort builder re-asserts the corrected counts. A test checks the new cohort equals `modelling.load()` row for row. |
| P2 | Missing categorical answers become an explicit `Unknown` category (previously the five conditions' unknowns were coded "No", audit M7) | Same rule in training and inference; the API accepts `"Unknown"`. |
| P3 | Primary LR: L2, unweighted, `C` from the grid {0.001, 0.01, 0.1, 1, 10, 100}, chosen by mean inner AP over 3 grouped inner folds (ties → smaller C); nested inside every outer fold; for the final model chosen by 5-fold grouped CV on all training rows | Training-only, cheap, and nested so the CV estimate includes the selection step. |
| P4 | XGBoost sensitivity: E1 default (300 trees, depth 4, learning rate 0.05, hist, unweighted), no search | As instructed. |
| P5 | Repeated grouped CV: 5 folds × 5 repetitions (seeds 42–46; repetition 0 reproduces the E1/E2 folds) | About 92 cases per validation fold; 5 folds keep enough cases per fold for AP; repetitions reduce dependence on one partition. Costs minutes. Fold scores are not independent: reported as mean, SD, range and SD of repetition means, with no significance tests. |
| P6 | Feature sets: `age_only`, `age_smoking` (references), `reduced` (primary), `full` (sensitivity) | The two references make the "why modest" argument reproducible in-repo (the audit's ablation scripts were outside the repository). |
| P7 | Operating points chosen on inner/out-of-fold training predictions only: `recall_0.60` (primary; matched to the proxy's recall), `max_f1` (ties → higher threshold), `matched_workload` (flag the same share as the proxy on the training side), `fixed_0.5` (reference) | E3 rules, plus the matched-workload comparison for the proxy. |
| P8 | Threshold transfer: the CV already measures it (threshold from inner OOF predictions applied to the refitted outer model); for the final model, the OOF threshold is compared with the refitted model's training-score distribution | Answers "does the number keep its meaning after refitting". |
| P9 | Recent-diagnosis sensitivity cohort: non-cases + cases with interview age − diagnosis age ≤ 2; older and unknown cases excluded (not relabelled); same CV design; LR reduced and full | As instructed; top-coding at 85 counted and reported. |
| P10 | Test set: one pre-specified evaluation after freezing; the primary model is the headline; LR-full, XGB-reduced and the proxy are evaluated in the same single run as pre-specified sensitivities; nothing is chosen from it; the command refuses to run twice | Rule 1 / Phase E. |
| P11 | Test uncertainty: stratified row bootstrap and PSU-cluster bootstrap (within strata), 2,000 resamples each; both treat the fitted model as fixed | Honest about what the intervals cover. |
| P12 | Serialization: `skops` (sklearn's secure format: loads only an explicit allow-list of types) + SHA-256 in a JSON manifest checked before loading | "Never load untrusted pickle." |
| P13 | Outputs: `results/final_v1/` (cv, final, test, figures, tables); artifacts `models/final_v1/` | Versioned, separate from E1–E3. |

## 4. Architecture

```text
src/lung_cancer_pipeline/
  config.py      paths, seeds, feature sets, input schema, CV settings
  data.py        target, cohort construction (re-interviews, design, diagnosis timing), loading with a test-set guard
  model.py       the one sklearn Pipeline: derive smoking_ever -> impute/one-hot/scale -> LR or XGBoost
  metrics.py     ranking, calibration, operating points, threshold rules, bootstrap
  cv.py          repeated nested grouped CV + figures              (python -m lung_cancer_pipeline cv)
  final.py       final fit, thresholds, artifacts, single test run  (train / evaluate-test)
  artifacts.py   skops save/load + manifest + hash check
  predict.py     input validation + scoring                        (predict)
api/main.py      FastAPI: GET /health, POST /predict (schema built from the artifact manifest)
app.py           Streamlit, optional; calls predict.py
tests/           pytest
Dockerfile, docker-compose.yml, requirements-api.txt
docs/report/     LaTeX report (+ build script generating tables/number macros from the saved CSVs)
```

Docker: `python:3.13-slim`, pinned runtime dependencies only (no xgboost, no data), non-root user, health check;
Compose mounts `models/final_v1` read-only so the container uses the same artifact file as local inference (verified
by SHA-256 from `/health` and by comparing probabilities).

## 5. Report

`docs/report/main.tex` + `sections/` following the 13 required sections + appendices; tables and key numbers generated
from the saved CSVs (`generated/`), figures copied from `results/` by the build script; TikZ for the cohort flow, CV
workflow and architecture diagrams (counts from the generated macros); compiled with pdflatex + bibtex.

## 6. Risks / open questions

- XGBoost runtime with 5 × 5 nested folds: estimated a few minutes on 24 cores.
- The skops allow-list must include the custom feature-derivation function; tested.
- The existing EDA figures describe the 149,928-adult midterm population; the report labels them so, and new
  descriptive figures for the corrected cohort use training rows only.
- `scripts/demo_model.py` / `models/demo_logreg.*` become superseded; kept, not deleted (deletion needs approval).
