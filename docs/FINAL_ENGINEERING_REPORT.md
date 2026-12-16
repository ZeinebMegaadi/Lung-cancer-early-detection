# Final engineering report

Date: 2026-12-04 · Branch `feature/ml-engineering-completion` (from `feature/final-ml-pipeline-docker` @ `40579c3`).
Nothing committed or pushed. Plan: [ENGINEERING_COMPLETION_PLAN.md](ENGINEERING_COMPLETION_PLAN.md).

## 1. Executive summary

The repository is now engineering-complete for an academic research project:

- **Environment:** dependencies are locked (`uv.lock`), and a fresh environment built from the lock alone passes
  every test.
- **Synthetic end-to-end test:** it runs the real `cv → train → evaluate-test → predict` code with no NHIS data.
- **CI** is defined: lint, tests, Docker build and smoke test, dependency and secret scans.
- **Docker image:** pinned by digest; installs hash-checked wheels.
- **Artifact guard:** the API now refuses to start with an artifact saved under another scikit-learn or skops
  version.
- **Report verification:** fails clearly when inputs are missing and checks evidence files against committed content
  hashes.

**final_v1 is unchanged.** 105 of 107 protected files are byte-identical. The two exceptions are the Docker smoke
record, rewritten for the new image, and one new hash file. No model was refit, and the held-out test set was not
touched.

Three research findings come out of the work. None changes final_v1.

> **Erratum (2026-12-15, final report audit).** Finding 1 and the spline bullet below overstate the result. Splines did
> not improve log-loss, but with 5 knots they moved the band ratios partly towards 1 (18–49: 0.41 → 0.52; 65–74:
> 1.20 → 1.06), so the experiment does not show that linear age is *not* a cause. An age × ever-smoking interaction
> also changed nothing (`results/experimental_v3/`). The supported statement is: the cause is not established. The
> text below is kept as written on 2026-12-04; see `docs/FINAL_REPORT_AUDIT.md`.

1. **The age-band miscalibration is real and stable, but it is not caused by linear age.** Restricted cubic splines
   did not improve log-loss or remove it.
2. **NHIS 2024 and 2025 are released and contain every variable**, about 265 new cases in total. This makes the first
   untouched validation set possible. A protocol is written; it has not been run.
3. **Two report errata:** the 7/23 split of the undeterminable cases should be 10/20, and §9.3/§11 attribute the
   miscalibration to linear age. The report PDF was not changed.

The scientific limitations stand as before. This is not a clinical, screening or early-detection model, and it is
validated only internally.

## 2. Initial verified state

- **Git:** branch `feature/final-ml-pipeline-docker`, in sync with origin. Untracked: `data/raw/nhis/adultpart20csv.zip`,
  `adultlong20csv.zip` and `results/final_v1/test/test_predictions.csv.gz`. These are the user's files and are left
  untracked.
- **CI:** no `.github/`, no lint configuration. `pyproject.toml` declared no dependencies; the requirements files used
  version ranges, without hashes.
- **Tests:** 51 passed, 1 skipped (the live-container test). Synthetic unit tests existed, but `cv.run`, `final.train`
  and `evaluate_test` never ran without NHIS data.
- **Report verification:** `verify_report_numbers.py` passed 14/14 locally, but needed three files that are not in
  Git, and crashed with a traceback without them.
- **Environment:** `.venv` (Python 3.13.12) held exactly the versions recorded in the artifact manifests.

## 3. Problems found

| # | Problem | Source |
| --- | --- | --- |
| 1 | No CI | prompt; confirmed |
| 2 | Main pipeline stages untested without NHIS data | prompt; partly true (unit tests existed) |
| 3 | No dependency lock; no hashes; `pyproject.toml` empty of dependencies | prompt; confirmed |
| 4 | Report verifier needs files not in Git; `test_predictions.csv.gz` was neither tracked nor ignored | prompt; confirmed |
| 5 | `FINAL_AUDIT.md` partly out of date | prompt; confirmed |
| 6 | Large files in history | prompt; mostly **derived** `data/clean` CSVs, not NHIS zips |
| 7 | **New:** `download_data.py` does not fetch the two 2020 linkage files `build-cohort` needs; an interrupted download leaves a partial file that later counts as complete | found here |
| 8 | **New:** skops loads an artifact under any scikit-learn version, so the API could start with an incompatible environment | found here |
| 9 | **New:** Docker base image floating (`python:3.13-slim`); `pip install .` fetched an unpinned build backend | found here |
| 10 | **New:** report numbers `dxUnkNA` = 7 / `dxUnkTop` = 23 come from a `cohort_summary.json` written by an earlier version of the code; the current code (same cohort) gives 10 / 20 | found here |
| 11 | Age-band calibration | prompt; confirmed, investigated (§12) |

## 4. Changes implemented

- **CI:** `.github/workflows/ci.yml`, three jobs.
  - Lint and tests: locked install, lock/export drift check, Ruff lint and format, cohort build when public data is
    reachable, pytest.
  - Docker: build, run with the committed artifact read-only, check the hash, one valid and one invalid request,
    non-root check.
  - Security: pip-audit on the hashed lock export, gitleaks over the full history.
  - Actions are pinned by commit SHA and the gitleaks image by digest. No secrets; nothing is published.
- **Synthetic tests:**
  - `make_synthetic_cohort()` generates the exact cohort schema; ids start with `SYNTH_`.
  - `tests/test_end_to_end.py` runs the production stages in a subprocess with `LCP_ROOT` set to a temp dir; the
    isolation is asserted. It covers train/test separation, valid metrics, the single-evaluation lock, serialisation
    and a reload through the API code path that reproduces the saved test scores, and the CLI `predict`.
  - `tests/test_verify_report.py` covers the verifier, schema errors, missing inputs, provenance and read-only
    behaviour.
  - New tests: a version-mismatch refusal, logs that never contain submitted answers, internal errors that stay
    generic, and the RCS basis.
- **Dependencies:**
  - `pyproject.toml` declares the inference stack with exact pins, plus the extras `research`, `app` and `notebook`
    and a `dev` group.
  - One `uv.lock`. `requirements.txt` and `requirements-api.txt` are hashed `uv export` outputs.
  - Python is fixed to 3.13.
- **Artifact guard:** `artifacts.check_versions()` runs in `artifacts.load()`. A scikit-learn or skops mismatch is a
  `ValueError`, so the container exits at start-up.
- **Docker:** base pinned to `python:3.13.18-slim@sha256:168d3a5d…`. Install with `--require-hashes
  --only-binary=:all:`. The package is on `PYTHONPATH`; there is no `pip install .`. `.dockerignore` is narrowed.
- **Report verifier:**
  - checks inputs and schemas first;
  - says where each missing file comes from;
  - exit codes 0 (match) / 1 (mismatch) / 2 (inputs missing);
  - reports provenance against `results/final_v1/verification/evidence_sha256.json` (decompressed-content hashes);
  - read-only.
- **Data acquisition:**
  - `download_data.py` gains a `nhis` sub-command and fetches the 2020 linkage files.
  - Downloads go to `*.part`, are renamed only after a zip CRC check, and existing files are never overwritten.
  - Checksums are compared with the new `data/raw/nhis/SHA256SUMS`; errors are clear.
  - `.gitignore` excludes the participant-level test predictions, `*.part` and tool caches.
- **Code quality:** Ruff lint and format on the maintained code. Historical scripts are excluded on purpose. Behaviour
  is unchanged; see §6.
- **Investigations:** `scripts/experimental_v2.py` → `results/experimental_v2/` (training rows only).
- **Documentation:** new `REPRODUCIBILITY.md`, `DEVELOPMENT.md`, `REPORTING_CHECKLIST.md` (TRIPOD+AI) and
  `TEMPORAL_VALIDATION_PROTOCOL.md`. Updated README (setup, tests, CI, verification, limitations, documentation map),
  the model card (explicit prohibited uses, environment, new calibration and subgroup evidence), methodology
  (exploratory follow-ups; the 10/20 split), DEMO_GUIDE, a dated update in FINAL_AUDIT, and `data/README.md`. A
  "historical" banner was added to `docs/modelling_findings_summary.html`.

## 5. Files

**Created:**

- `.github/workflows/ci.yml`
- `uv.lock`
- `data/raw/nhis/SHA256SUMS`
- `results/final_v1/verification/evidence_sha256.json`
- `results/experimental_v2/` (README and 5 outputs)
- `scripts/experimental_v2.py`
- `tests/test_end_to_end.py`, `tests/test_verify_report.py`, `tests/test_experimental_v2.py`
- `docs/ENGINEERING_COMPLETION_PLAN.md`, `FINAL_ENGINEERING_REPORT.md`, `REPRODUCIBILITY.md`, `DEVELOPMENT.md`,
  `REPORTING_CHECKLIST.md`, `TEMPORAL_VALIDATION_PROTOCOL.md`

**Modified:**

- Configuration: `.dockerignore`, `.gitignore`, `Dockerfile`, `pyproject.toml`, `requirements.txt`,
  `requirements-api.txt`
- Code: `api/main.py`, `app.py` (formatting only), `scripts/docker_smoke.py`, `scripts/download_data.py`,
  `scripts/posthoc_checks.py` (import split only), `scripts/verify_report_numbers.py`, every file in
  `src/lung_cancer_pipeline/` (formatting; intended edits in `artifacts.py` and `data.py`)
- Tests: `tests/conftest.py`, `tests/test_api.py`, `tests/test_data.py`, `tests/test_preprocessing_model.py`,
  `tests/test_metrics_cv.py` (formatting)
- Docs: `README.md`, `data/README.md`, `docs/DEMO_GUIDE.md`, `docs/FINAL_AUDIT.md`, `docs/methodology.md`,
  `docs/model_card.md`, `docs/modelling_findings_summary.html` (banner)
- Evidence: `results/final_v1/verification/docker_smoke.json` (new image `sha256:8fb8478f80d1`, 11/11)

**Deliberately unchanged:**

- `models/final_v1/*` and all of `results/final_v1/{cv,final,test,posthoc,figures}`
- `results/final_v1/cv_superseded_ap_selection/`, `results/modelling/` (E1–E3)
- `data/processed/` (cohort), `data/raw`, `data/clean`
- `docs/report/**` (LaTeX source and PDF), `report/` (midterm)
- `legacy/`, `scripts/modelling.py`, `scripts/demo_model.py` and the other midterm scripts
- `CHANGES_PLAN.md` and `models/demo_logreg.*` (local only; excluded / ignored)
- the user's three untracked files

## 6. Test evidence (all run on 2026-12-04)

| Check | Result |
| --- | --- |
| `ruff check .` / `ruff format --check .` | all checks passed / 45 files formatted |
| `uv lock --check`; regenerated exports byte-identical | pass |
| `pytest` with the live container (`LCP_API_URL`) | **66 passed, 0 skipped** (real-data and artifact tests included) |
| `pytest` in a fresh env built from `uv.lock` alone (no container) | 65 passed, 1 skipped (the live-container test) |
| Synthetic end-to-end (`tests/test_end_to_end.py`) | 6 passed, about 10 s |
| Formatting is behaviour-neutral | `model.py`, `cv.py`, `config.py`, `predict.py`, `__init__.py`, `test_metrics_cv.py` and `app.py` are semantically identical to HEAD (`ast.unparse` comparison); every other difference is an intended edit |
| `verify_report_numbers.py` | 14/14 match; both evidence files match their committed hashes; exit 2 with sources named when inputs are missing |
| Cohort rebuilt from raw into a temp root | decompressed content identical to the cohort final_v1 used (`0e47a26b…`) |
| Docker build / `docker_smoke.py` | built; healthy; **11/11**; container = local pipeline (max diff 2.1e-17) |
| Container with a manifest claiming scikit-learn 1.8.0 | refuses to start (exit 1, "version mismatch") |
| Mount / user | `/models` read-only; user `app` (uid 10001); no CSV, zip or skops files in the image |
| pip-audit 2.10.1 on `requirements.txt` | no known vulnerabilities |
| gitleaks 8.30.1, full history (35 commits) | no leaks. Working tree: 56 findings, all inside the git-ignored `.venv/` (third-party test fixtures), 0 in project files |
| Markdown link check (22 files) | 0 broken |
| Protected files (107 hashed before work) | 105 identical; 2 intended (smoke record rewritten; new hash file) |
| Not run | the CI workflow on GitHub (needs a push); report PDF build (source unchanged) |

## 7. CI status

The workflow is written and its YAML parses. Every step was executed locally with the same commands. It has **not
run on GitHub**, because nothing was pushed. The first push will show whether runner-specific details hold: gitleaks
running as the runner's uid, and CDC reachability for the optional cohort step.

## 8. Dependency reproducibility

The core numerical stack in the lock equals the training environment exactly: numpy, pandas, scikit-learn, scipy,
skops, joblib, statsmodels, xgboost. Only transitive tooling differs, at patch or minor level (for example
threadpoolctl 3.7 → 3.8, Jupyter components). `uv sync` aligned the project's `.venv` to the lock; the numerical
versions did not move. Python is fixed to 3.13. Docker uses 3.13.18 and the artifacts were trained on 3.13.12, a
patch-level difference; container predictions match local ones to 2e-17.

## 9. Docker verification

See §6. The CI Docker job repeats a smaller version of the smoke test with curl and jq.

## 10. Model artifact integrity

`lr_reduced@final_v1+8aa1ec783746` (SHA-256 `8aa1ec78…61a2cfe`), `lr_full` and `xgb_reduced` are unchanged and match
the `test_run.json` lock. Loading now checks three things: the SHA-256, the skops type allow-list, and the
scikit-learn/skops versions.

## 11. Research methodology changes

**None to final_v1.** No refit, threshold change, feature change or test use. The exploratory work lives in a
separate script and folder, is labelled exploratory, and saved no model. `models/experimental_v2/` was deliberately
not created, because no candidate was justified.

## 12. Calibration findings

Training out-of-fold predictions only, all 5 repetitions
([results/experimental_v2/README.md](../results/experimental_v2/README.md)):

- **The age-band pattern holds:**

  | Age | O/E (95% CI) | Cases | Range over 5 repetitions |
  | --- | --- | ---: | --- |
  | 18–49 | 0.41 (0.22–0.68) | 14 | 0.40–0.41 |
  | 65–74 | 1.20 (1.02–1.40) | 159 | 1.19–1.20 |

  The under-50 estimate rests on few events, but its interval excludes 1. Within the 75–85 band, the calibration
  slope is 0.71.
- **Age as a restricted cubic spline** (3, 4 or 5 knots, fitted inside the folds; same folds and C as final_v1). No
  candidate improves mean log-loss (Δ +0.00001 to +0.00005). AP and ROC-AUC are unchanged within noise. With 5 knots
  the band ratios move towards 1, but under 50 the ratio stays at 0.52, and overall slope and intercept drift. **Linear
  age is not the main cause.** The harness reproduces final_v1's saved out-of-fold predictions to 4.8e-9, so the
  comparison is clean.
- **Report errata (report not changed; for the team to decide):**
  1. §3.7: "an age not ascertained (7 cases), … lower bound ≤ 2 (23 cases)" should be 10 and 20. Three cases with
     interview age 85 and no diagnosis age were counted as top-coded. Totals, cohort and models are unaffected.
     Fixing it means regenerating `data/processed/cohort_summary.json` and rebuilding the report.
  2. §9.3 and §11 say the miscalibration arises "because age enters linearly" and that a non-linear age term would be
     "the natural fix". The follow-up does not support this. Suggested wording: "the cause is unexplained; a spline
     for age did not remove it".

## 13. Subgroup analysis findings

- O/E is 0.96–1.01 in every sex and race/ethnicity group. This is **largely mechanical**, because these are one-hot
  model inputs; it is not evidence of fairness.
- Calibration slopes are estimable only for White (376 cases), Female and Male. Black has 39 cases. AIAN, AIAN and
  other, Asian, Hispanic and Other or multiple each have 1–18 cases: no conclusion is possible.
- The analysis is unweighted, so the survey design is not reflected. Differences in a lifetime-history target mix
  diagnosis, survival and reporting.

No fairness, clinical-safety or causal claim is made.

## 14. Temporal validation readiness

NHIS 2024 (32,629 adults, 145 cases) and NHIS 2025 (24,215 adults, 120 cases) are released on the CDC FTP. All 23 raw
variables exist, and the predictor code sets are identical to 2023's. 2025 uses a **new sample design** (46 strata,
new PSU coding), so variance estimation must stay within year. Not verified: questionnaire wording, re-interviews and
weighting changes (the codebooks could not be read automatically). A pre-specified protocol is in
[TEMPORAL_VALIDATION_PROTOCOL.md](TEMPORAL_VALIDATION_PROTOCOL.md). The data were not scored.

## 15. Security considerations

- **No secrets:** none in the history or project files. CI needs none and has `contents: read` only.
- **Pinning:** dependencies are hash-pinned; the base image and gitleaks are pinned by digest; Actions by SHA.
- **Container:** non-root, read-only model mount, no data in the image.
- **Model loading:** skops type allow-list, SHA-256 check and version guard.
- **Logs:** they hold field names and validation messages only, never submitted values (tested). Internal errors
  return a generic 500 (tested).
- **Deliberately not added:** authentication and rate limiting, because this is a local research demonstration.
  Both are needed before any network exposure.

## 16. Remaining technical debt

- Report errata (§12) and TRIPOD+AI gaps (items 1, 2, 10, 17–19; [REPORTING_CHECKLIST.md](REPORTING_CHECKLIST.md)).
- The two 2020 linkage zips are untracked. Committing them (300 KB) makes `build-cohort` work offline and in CI.
- Row-level evidence files are not in Git. Teammates need them shared out of band, and can verify them against
  `evidence_sha256.json`.
- **Historical scripts:** excluded from Ruff; `run_all.py` still covers the midterm pipeline only.
- **Starlette warning:** a deprecation warning about `httpx` in the test client (harmless until Starlette drops it).
- **`__main__` help text:** the formatter removed the 2-space indent of the command list in `--help`; cosmetic only.
- **Git history** of about 80 MB of old derived CSVs. Not rewritten; that needs team approval.
- **No type checking.**

## 17. Limitations

The engineering work cannot change the scientific limits:

- the target is a self-reported lifetime history among survivors;
- features are measured at interview (reverse causation; age at interview ≠ age at diagnosis);
- probabilities are on the unweighted NHIS sample scale;
- weighted analyses are sensitivity checks, not design-based inference;
- the comparator is a proxy, not USPSTF eligibility;
- validation is internal only.

ROC-AUC 0.86–0.87 does not show clinical usefulness; precision at the operating point is about 2%.

## 18. Recommended next steps

1. Review and commit this branch. Push it so CI runs once on GitHub.
2. Decide on committing the 2020 linkage zips, and on sharing the evidence files.
3. Fix the two report errata and add the missing TRIPOD+AI statements (ethics, funding, conflicts, sample size, PPI);
   then rebuild the report.
4. Run the temporal validation on NHIS 2024–2025, after a person has checked the codebooks (protocol §1).
5. Only after that, and only if justified, consider a new model version, validated on data it has never seen.

## Completion matrix

| Area | Initial status | Work completed | Verification | Final status |
| --- | --- | --- | --- | --- |
| ML pipeline | Shared pipeline, frozen artifacts | Version guard; formatting only elsewhere | AST comparison; 66 tests; protected hashes | Complete |
| Reproducibility | Seeds fixed; no lock; verifier needs untracked files | Lock; cohort rebuild check; verifier with provenance; REPRODUCIBILITY.md | Fresh env; identical cohort content; 14/14 | Complete with limitations (row-level evidence shared out of band) |
| Synthetic testing | Unit-level only | Synthetic cohort; end-to-end through the real stages; verifier tests | 6 + 4 tests pass without NHIS data | Complete |
| CI/CD | None | 3-job workflow, pinned | Every step run locally; YAML parsed | Complete with limitations (not yet run on GitHub) |
| API | Validated inputs, hash-checked model | Version guard; log and error-leak tests | Tests; container refuses a mismatched artifact | Complete |
| Docker | Floating base; unpinned build backend | Digest-pinned; hashed binary-only install | Build; 11/11 smoke; read-only mount; non-root | Complete |
| Dependencies | Ranges, no hashes | `uv.lock` + hashed exports; drift check | `uv lock --check`; pip-audit clean | Complete |
| Data management | 2020 files missing from the downloader; partial-download bug | Downloader fixed; SHA256SUMS; ignore rules; history quantified | No-op run; failure path; checksums match CDC sizes | Complete with limitations (history not rewritten; 2020 zips untracked) |
| Calibration | Age-band issue (repetition 0) | All repetitions; RCS experiment | Harness reproduces final_v1 OOF to 4.8e-9 | Complete (exploratory; nothing adopted) |
| Subgroup analysis | Not done for sex or race | Exploratory table with intervals and reliability flags | Script output | Complete with limitations (unweighted; small groups) |
| Documentation | Mostly current; some stale claims | 4 new docs; 7 updated; documentation map | Link check 0 broken | Complete |
| Research reporting | No checklist | TRIPOD+AI map, PROBAST notes, errata | Against the official TRIPOD+AI PDF | Partially complete (report gaps and errata need the team; PDF unchanged) |
