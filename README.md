# Adults reporting a lung-cancer history: a cross-sectional research pipeline (NHIS 2019–2023)

**Research report (PDF):** [docs/report/project_research_report.pdf](docs/report/project_research_report.pdf) ·
**Presentation guide:** [docs/DEMO_GUIDE.md](docs/DEMO_GUIDE.md) · **Model card:** [docs/model_card.md](docs/model_card.md)

## 1. What the project does

It measures how well survey answers from the US National Health Interview Survey (NHIS 2019–2023) identify adults
who **report having ever been told they had lung cancer**, and how much of that identification depends on answers
that may be consequences of the diagnosis. It provides:

- a corrected, verified cohort;
- one shared preprocessing-and-model pipeline;
- repeated nested grouped cross-validation, plus a single held-out test evaluation;
- a frozen, hash-verified model artifact;
- a FastAPI service in Docker;
- a pytest suite;
- a LaTeX research report generated from the saved results.

## 2. What it does not do

It does **not** detect lung cancer early, diagnose it, screen for it, or predict who will develop it. The cases are
survivors interviewed a median of 3 years after their diagnosis, and every answer was given at interview. The output
is a research score with no clinical validity. The repository name records where the project started, not what it
supports.

## 3. Dataset and target

- **Source:** NHIS adult public-use files 2019–2023 (NCHS/CDC).
- **Target:** `CANEV_A == 1 and LUNGCAN_A == 1`, ever told by a doctor of lung cancer (refused/unknown answers removed).
- **Cohort:** 2020 re-interviews of 2019 adults are removed, leaving one row per participant.

| Population | Adults | Cases |
| --- | ---: | ---: |
| Corrected cohort | 139,527 | 570 |
| Training (all CV, selection, thresholds, final fit) | 111,565 | 459 |
| Held-out test (evaluated once, after freezing) | 27,962 | 111 |

**Final design:**

- **Primary model:** unweighted L2 logistic regression on the *reduced, less reverse-causation-prone* feature set
  (age, sex, race/ethnicity, education, income, ever-smoking, e-cigarette use, asthma, hypertension, heart disease,
  diabetes).
- **Sensitivity analyses:**
  - the full feature set (+ COPD, self-rated health, BMI, current vs former smoking);
  - XGBoost (E1 default);
  - cases diagnosed ≤ 2 years before interview.
- **Regional features** (PM2.5, regional smoking, regional incidence) are excluded from modelling. They added nothing
  measurable.

**Results:**

| | AP (no-skill ≈ 0.004) | ROC-AUC | Calibration slope |
| --- | --- | --- | --- |
| CV, primary (25 folds, mean ± SD) | 0.024 ± 0.005 | 0.855 ± 0.017 | 0.99 |
| CV, full feature set (upper bound) | 0.048 ± 0.007 | 0.895 | 1.01 |
| **Test, primary (once)** | **0.025** (95% 0.019–0.040) | **0.867** (0.840–0.892) | 1.05 (0.91–1.21) |

Calibration is good **overall**, not within age bands: a post hoc check on training out-of-fold predictions gives
O/E 0.41 at ages 18–49 and 1.20 at 65–74, because age enters linearly (`scripts/posthoc_checks.py`, report §9.3).

At the frozen threshold (training recall 0.60), the primary model flags 12.4% of test adults and finds 62% of cases.
Precision is 0.020. The age/ever-smoking proxy flags 21.8% for 67% of cases (precision 0.012).

## 4. Project structure

```text
src/lung_cancer_pipeline/   the final pipeline package
  config.py                 every fixed setting (paths, seed, expected counts, schema, feature sets, CV design)
  data.py                   target, cohort construction, diagnosis timing, guarded loading, grouped folds
  model.py                  the ONE sklearn pipeline (derive -> impute/one-hot -> scale -> LR or XGBoost)
  metrics.py  cv.py  final.py  artifacts.py  predict.py  figures.py  __main__.py (CLI)
api/main.py                 FastAPI service (/health, /predict)
app.py                      optional Streamlit presentation app (uses predict.py)
tests/                      pytest suite
Dockerfile, docker-compose.yml, requirements-api.txt
models/final_v1/            frozen artifacts (*.skops + *.json manifest; committed; produced by `train`)
results/final_v1/           cv/, final/, test/, figures/, verification/ (new, versioned)
results/modelling/          historical E1, E2, E3 (unchanged)
results/figures, tables     midterm EDA outputs
data/                       raw/, clean/, processed/ (see data/README.md)
docs/                       report/ (LaTeX), methodology.md, model_card.md, DEMO_GUIDE.md, AUDIT_PHASE_A.md,
                            PHASE_B_PLAN.md, FINAL_AUDIT.md
scripts/                    midterm pipeline, historical modelling.py (E1-E3), docker_smoke.py
report/                     midterm LaTeX report (unchanged)
legacy/                     earlier Streamlit demo, kept for the record
```

## 5. Environment setup

Python 3.13 (tested 3.13.12). From the repository root:

```bash
python -m venv .venv
# Windows: .venv\Scripts\Activate.ps1     macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
pip install -e .
```

## 6. Reproduce training

The raw NHIS files are needed (`python scripts/download_data.py`; see [data/README.md](data/README.md)).

```bash
python run_all.py                                   # midterm cleaning -> data/clean (about 2 min)
python -m lung_cancer_pipeline build-cohort         # corrected cohort; asserts every count
python -m lung_cancer_pipeline cv --workers 16      # repeated nested grouped CV (about 6 min on 20 cores)
python -m lung_cancer_pipeline train                # frozen artifacts -> models/final_v1 (about 30 s)
python -m lung_cancer_pipeline figures              # figures from the saved CSVs
python scripts/posthoc_checks.py                    # post hoc: age-band calibration (training), test slope interval
```

Seeds are fixed: 42, with outer-CV repetitions using 42–46. Logs go to `results/final_v1/logs/`. All settings are in
`src/lung_cancer_pipeline/config.py`.

## 7. Evaluate

```bash
python -m lung_cancer_pipeline evaluate-test        # the single held-out evaluation; refuses to run twice
```

This command has **already been run** (2026-12-03). Its results are in `results/final_v1/test/`, and the lock file
`test_run.json` records which artifacts were evaluated. Do not delete it to re-run: a second look at the test set
must be a documented decision.

## 8. Run inference

```bash
python -m lung_cancer_pipeline predict examples/request.json
```

The input is the 11 fields in `examples/request.json`. Categorical answers may be `"Unknown"`; `age` may be `null`
(imputed with the training median inside the pipeline). Invalid values and missing or extra fields are rejected with a
message naming the field.

## 9. Docker

```bash
docker compose up -d --build                         # build the image and start the API on http://localhost:8000
curl http://localhost:8000/health
curl -X POST http://localhost:8000/predict -H "content-type: application/json" -d @examples/request.json
python scripts/docker_smoke.py                       # 11 checks; container must equal the local pipeline
docker compose logs -f api                           # structured JSON logs
docker compose ps                                    # status (healthy)
docker compose down                                  # stop
```

The image contains code and pinned runtime dependencies only. The frozen artifact `models/final_v1/` is committed to the
repository and mounted read-only, so the API, `predict` and the Streamlit app run **without the NHIS data and without
retraining**. API documentation: <http://localhost:8000/docs>.

Optional presentation app: `python -m streamlit run app.py`.

## 10. Tests

```bash
python -m pytest                                     # unit + data + artifact tests
LCP_API_URL=http://localhost:8000 python -m pytest   # also the live-container test
```

Latest run: **52 passed, 0 failed, 0 skipped** (`results/final_v1/verification/pytest.xml`). Tests marked `data` or
`artifact` skip automatically when the NHIS data or the trained artifact are absent.

## 11. Research report

[docs/report/project_research_report.pdf](docs/report/project_research_report.pdf), 45 pages. To rebuild it (needs
`pdflatex` and `bibtex`, e.g. MiKTeX or TeX Live):

```bash
python docs/report/build.py      # regenerates tables + number macros from the saved outputs, then compiles
```

The midterm report is unchanged in `report/`.

## 12. Important limitations

- The outcome is a **lifetime, self-reported** history held by **survivors**, not incident disease.
- Features are reported at interview. Reverse causation is possible even in the reduced set, and the full set's higher
  AP is an upper bound.
- Signal is weak: age and smoking carry most of it. Precision at useful recall is about 2%.
- Probabilities are on the **unweighted NHIS sample** scale (0.41%), not the US population's (about 0.31%), and are
  mis-calibrated across age bands (over-predicted under 50, under-predicted at 65–74).
- Validation is internal: grouped CV and one split of the same survey. Weighted metrics are a sensitivity, not
  design-based inference.
- The comparator is a **USPSTF-age/ever-smoking proxy**, not USPSTF eligibility (no pack-years or quit years).

## Data sources

| Source | Content | Link |
| --- | --- | --- |
| NHIS 2019–2023 (CDC/NCHS) | adult interviews: demographics, smoking, conditions, cancer history | <https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Datasets/NHIS/> |
| EPA AirData, BRFSS, US Cancer Statistics | regional context (midterm EDA only) | see `scripts/download_data.py` |

## Authors

Maether Guennichi, Israa Daasi, Mayssa Gloulou, Zeineb Megaadi, Hiba Allah Msallem, Nouha Aouinti, Aicha Lassoued.
CS434 Data Science, instructor Dr. Dorra Louati, MedTech – Mediterranean Institute of Technology (SMU).
