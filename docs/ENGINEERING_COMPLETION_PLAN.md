# Engineering completion plan

Date: 2026-12-04. Branch: `feature/ml-engineering-completion` (from `feature/final-ml-pipeline-docker` @ `40579c3`).
Every row was checked against the repository before it was planned. "Methodology" = whether the item changes how the
final_v1 research results were produced. None does. Outcomes: [FINAL_ENGINEERING_REPORT.md](FINAL_ENGINEERING_REPORT.md).

## Starting state (verified)

- Working tree: three untracked files belong to the user and are left untracked: `data/raw/nhis/adultlong20csv.zip`,
  `data/raw/nhis/adultpart20csv.zip` and `results/final_v1/test/test_predictions.csv.gz`.
- `.venv` is Python 3.13.12 and has exactly the versions recorded in `models/final_v1/*.json`.
- Baseline `pytest`: 51 passed, 1 skipped (the live-container test). `verify_report_numbers.py`: 14/14 match.
- SHA-256 of all 107 files under `models/`, `results/final_v1/`, `results/modelling/` and `data/processed/` were
  snapshotted before any change. They are compared again at the end.

## Candidate issues

| # | Claim | Verified? | Proposed solution | Risk | Files | Verification | Methodology |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 1 | No CI | Yes: no `.github/` | One workflow with three jobs: lint+test, Docker build, security (pip-audit, gitleaks). Actions pinned by commit SHA | Low | `.github/workflows/ci.yml` | Same commands run locally; YAML parsed | No |
| 2 | No synthetic end-to-end test | Partly. Synthetic unit tests exist (`tests/conftest.py`), but `cv.run`, `final.train` and `final.evaluate_test` never run without NHIS data | Synthetic cohort file in the real schema; run the real CLI stages in a subprocess with `LCP_ROOT` set to a temp dir, so no path can reach the real results | Low. Isolation enforced by `LCP_ROOT` plus an explicit assertion | `tests/conftest.py`, `tests/test_end_to_end.py` | pytest | No |
| 3 | Dependencies not locked | Yes. `pyproject.toml` declares no dependencies; `requirements.txt` uses ranges; nothing has hashes | `uv` with `uv.lock`. Inference stack pinned to the artifact's versions. `requirements*.txt` become `uv export` outputs with hashes, for pip and Docker | Medium: must not move sklearn/skops | `pyproject.toml`, `uv.lock`, `requirements*.txt` | `uv lock --check`; fresh `uv sync` and full test run; artifact loads | No |
| 4 | `verify_report_numbers.py` needs uncommitted files | Yes. It needs `test_predictions.csv.gz` (untracked and **not ignored**), `cv/oof_all.csv.gz` and `data/processed/cohort_summary.json` (both ignored), and gives a raw traceback without them | Check inputs and schema first and fail with the source of each file. Check shared evidence against committed SHA-256 values. Read-only. Synthetic test. Row-level predictions stay out of Git (ignored) until the team decides otherwise | Low | `scripts/verify_report_numbers.py`, `results/final_v1/verification/evidence_sha256.json`, `.gitignore`, test | pytest; run on the real files | No |
| 5 | `FINAL_AUDIT.md` outdated | Yes. "52 passed, 0 skipped" holds only with a live container; "subgroup calibration not evaluated" will be superseded | Add a dated update section; keep the original text | Low | `docs/FINAL_AUDIT.md` | Read | No |
| 6 | Large NHIS files in history | Partly. NHIS zips are about 21 MB. The 80 MB pack is mostly old versions of the **derived** `data/clean/*.csv` (17–34 MB each) | Quantify and document. No history rewrite (published branches; needs team approval) | None | report | `git count-objects` | No |
| 7 | Superseded-file clutter | Yes, but each file is listed as historical in `FINAL_AUDIT.md` | Keep every file. Add a one-line status where a file has no label | None | docs | Read | No |
| 8 | Age-band calibration | Yes: O/E 0.41 (18–49) and 1.20 (65–74) reproduce from `posthoc/age_band_calibration.csv` | Check against all 5 CV repetitions. Separate experiment (age spline), training-only CV, in `results/experimental_v2/`. No held-out test use | Low: separate script and output folder | `scripts/experimental_v2.py`, `results/experimental_v2/` | Script output; final_v1 hashes unchanged | **Exploratory only**; final_v1 unchanged |
| 9 | `download_data.py` | **New finding.** It does not download `adultpart20csv.zip` and `adultlong20csv.zip`, which `build-cohort` needs. An interrupted download leaves a partial file that is later treated as complete | Add both files; write to `*.part` and rename only after a zip integrity test. Never overwrite an existing file | Low | `scripts/download_data.py` | Run against the existing files (no-op) | No |
| 10 | API can start with an incompatible artifact | **New finding.** skops loads an artifact saved with another scikit-learn version | Refuse to load when the manifest's scikit-learn/skops versions differ from the installed ones | Low | `src/lung_cancer_pipeline/artifacts.py`, test | pytest; Docker smoke | No |
| 11 | Liveness/readiness endpoints | Not needed. The model is loaded and hash-checked at import, so the process cannot be live without being ready; `/health` already reports artifact identity | No change; documented | None | — | — | No |
| 12 | Lint/format | No Ruff config | Ruff (lint + format, 120 columns) on the package, API, tests and new scripts. Historical scripts are excluded so their history stays readable | Low: formatting only | `pyproject.toml`, formatted files | `ruff check`, `ruff format --check`, full tests | No |
| 13 | Type checking | Code is almost unannotated | Not added (mostly noise at this size); documented | None | — | — | No |
| 14 | Temporal validation | **New finding.** NHIS 2024 and 2025 adult files are released (CDC FTP). All 23 raw variables exist, with identical code sets. 2025 uses a new sample design (46 strata) | Document a pre-specified protocol. Do not score the data | None | `docs/REPRODUCIBILITY.md` §5 | Header and code-set check | No |
| 15 | Reporting checklist | None exists | TRIPOD+AI item-by-item map (official 2024 checklist), with PROBAST notes | None | `docs/REPORTING_CHECKLIST.md` | Read | No |
| 16 | Docker base image unpinned | `python:3.13-slim` (floating) | Pin `python:3.13.18-slim@sha256:168d3a5d…` (digest read from `docker image inspect`). Install from the hashed lock; put the package on `PYTHONPATH` instead of `pip install .` (no unpinned build backend fetched) | Low | `Dockerfile`, `.dockerignore` | Build + smoke test | No |
