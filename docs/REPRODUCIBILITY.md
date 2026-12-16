# Reproducibility

How to recreate the environment, the data and the reported numbers, and what cannot be recreated.
Day-to-day commands (tests, lint, CI): [DEVELOPMENT.md](DEVELOPMENT.md).

## 1. Environment

- **Python 3.13 only.** The artifacts were trained on 3.13.12. `pyproject.toml` says `>=3.13,<3.14`.
- **One lock:** `uv.lock`, managed by [uv](https://docs.astral.sh/uv/).
- **Exact pins** for the inference stack in `pyproject.toml`: numpy 2.5.4, pandas 3.1.0, scikit-learn 1.9.1,
  scipy 1.18.1, skops 0.16.0, fastapi, pydantic, uvicorn. A skops artifact must be loaded with the scikit-learn it was
  saved with. `artifacts.load()` **refuses** to load an artifact whose manifest records a different scikit-learn or
  skops version, so the API cannot start silently with an incompatible environment.
- **pip users and Docker** install from `requirements.txt` (everything) and `requirements-api.txt` (inference only).
  Both are `uv export` outputs with hashes, never edited by hand. CI fails if they drift from `uv.lock`.

| Extra / group | For | Installed by |
| --- | --- | --- |
| (core) | API, `predict`, artifact loading | always |
| `research` | `cv`, `train`, `figures`, E1–E3, midterm EDA (statsmodels, matplotlib, seaborn, xgboost, imbalanced-learn, psutil) | `--all-extras` |
| `app` | Streamlit demo | `--all-extras` |
| `notebook` | Jupyter notebook | `--all-extras` |
| `dev` group | pytest, httpx, ruff | default with uv |

```powershell
# Windows PowerShell (Linux/macOS: identical commands)
uv sync --locked --all-extras          # creates .venv exactly as locked; fails if uv.lock is stale
uv run pytest                          # or activate: .venv\Scripts\Activate.ps1  (source .venv/bin/activate)
```

Without uv:

```powershell
py -3.13 -m venv .venv; .venv\Scripts\Activate.ps1      # Linux/macOS: python3.13 -m venv .venv && source .venv/bin/activate
pip install --require-hashes -r requirements.txt
pip install --no-deps -e .
```

**Changing a dependency:** edit `pyproject.toml`, run `uv lock`, re-export both requirement files (the commands are
in their headers), and run the full tests. Moving scikit-learn or skops means the final_v1 artifacts no longer load:
that is a new model version, not an upgrade.

**Verified 2026-12-04:** a fresh environment built from `uv.lock` alone has the same Python, numpy, pandas,
scikit-learn, scipy, skops, joblib, statsmodels and xgboost versions as the environment that trained final_v1, and the
full suite passes in it. The Docker image installs `requirements-api.txt` with `--require-hashes --only-binary=:all:`
on a digest-pinned base image.

## 2. Data

| Data | Public-use? | In Git? | Needed for | How to get it |
| --- | --- | --- | --- | --- |
| NHIS adult files 2019–2023 (`data/raw/nhis/adult{19..23}csv.zip`) | Yes (NCHS public-use) | yes (historical) | `build-cohort` | committed; or `scripts/download_data.py nhis` |
| NHIS 2020 linkage files (`adultpart20csv.zip`, `adultlong20csv.zip`) | Yes | **no** (untracked) | `build-cohort` (2020 weights, re-interview link) | `python scripts/download_data.py nhis` |
| `data/clean/*` (midterm cleaning output) | derived from public-use | yes | `build-cohort` | committed; or `python run_all.py` |
| `data/processed/cohort.csv.gz` | derived | no (ignored) | CV, train, tests marked `data` | `python -m lung_cancer_pipeline build-cohort` (5 s) |
| EPA, BRFSS, USCS | Yes | yes | midterm EDA only | `scripts/download_data.py epa brfss uscs` |

NHIS public-use files are released by NCHS for research use. NCHS's data-use terms forbid any attempt to identify
respondents or link them to other data for that purpose. The files carry no direct identifiers, and redistribution of
the unchanged files is common practice. They are kept in Git because they already are and teammates rely on them.

**Recommendation for the team:** also commit the two 2020 linkage files (300 KB, same status as the committed NHIS
zips). Then `build-cohort` works from a fresh clone without network access, and CI runs the real-data tests without
downloading. Until then, CI downloads them from CDC and skips the data tests if CDC is unreachable.

**Integrity:** `data/raw/nhis/SHA256SUMS` holds the hashes of the seven NHIS files the cohort was built from. On
2026-12-04 the CDC copies had the same sizes. `download_data.py` checks every zip's CRCs, never overwrites an existing
file, writes to `*.part` first, and reports a checksum mismatch instead of "fixing" it.

**Cohort reproducibility (verified 2026-12-04):** `build-cohort` run from the raw and clean files into a separate
folder gives a cohort whose **decompressed content** is byte-identical to the one final_v1 was trained on (SHA-256
`0e47a26b…`). The `.csv.gz` file hash itself differs between runs, because gzip stores a timestamp, so compare
content, not the compressed file.

## 3. Rebuilding the results

```powershell
python scripts/download_data.py nhis                # only missing files
python -m lung_cancer_pipeline build-cohort         # asserts every count (139,527 / 570; 111,565 / 459; 27,962 / 111)
python -m lung_cancer_pipeline cv --workers 16      # about 6 min on 20 cores; training rows only
python -m lung_cancer_pipeline train                # writes models/final_v1: OVERWRITES the frozen artifacts
python -m lung_cancer_pipeline figures
python docs/report/build.py                         # needs pdflatex + bibtex; --publish replaces the PDF
```

> `train` and `cv` overwrite `models/final_v1/` and `results/final_v1/`. To reproduce without touching the frozen
> run, point the package at a scratch copy: `$env:LCP_ROOT = "D:\scratch\lcp"` (bash: `export LCP_ROOT=...`), with
> `data/` copied there. Every path derives from `LCP_ROOT`.

`evaluate-test` has been run **once** (2026-12-03) and refuses to run again. It must not be re-run to "reproduce" the
test results. Those are verified from the saved predictions (section 4).

## 4. Verifying the report's numbers

```powershell
python scripts/verify_report_numbers.py      # exit 0 = 14/14 match; 1 = mismatch; 2 = inputs missing
```

It recomputes 14 headline numbers from the participant-level predictions and compares them with
`docs/report/generated/numbers.tex`. It is read-only and never fits or evaluates anything.

| Input | In Git? | Where it comes from |
| --- | --- | --- |
| `results/final_v1/test/test_predictions.csv.gz` | **no** (ignored) | written once by `evaluate-test`; ask the team for the original file |
| `results/final_v1/cv/oof_all.csv.gz` | no (ignored) | the team, or regenerate with `cv` (training rows only) |
| `data/processed/cohort_summary.json` | no (ignored) | `build-cohort` |
| `docs/report/generated/numbers.tex`, `models/final_v1/lr_reduced.json` | yes | — |

**Decision on row-level evidence (2026-12-04):** the two prediction files stay out of Git.

- They are participant-level: NHIS household ids, outcome and scores.
- They are not needed to use the model.
- The team has not approved publishing them.

Instead, `results/final_v1/verification/evidence_sha256.json` (committed) holds the SHA-256 of their **decompressed
content**. A teammate who receives the files can check that they are the originals; the script prints this check.
Committing them would add 0.7 MB (test) and 18 MB (OOF). The disclosure risk is low (the same public-use
ids are already in Git), but the decision is the team's.

## 5. Git history size

The packed repository is about 80 MB. Most of it is earlier versions of the **derived** `data/clean/*.csv` files
(17–34 MB each, several versions), not the NHIS zips (about 21 MB). Removing them from history would mean rewriting
published branches. That needs everyone's agreement and is not done. Keeping new large derived files out of Git
(`data/processed/` is ignored) is enough to stop further growth.

## 6. What is not reproducible

- The held-out test evaluation itself: by design, it is done once.
- File timestamps and gzip headers.
- Exact floating-point output on other CPU architectures. Expect agreement to about 1e-12 in probabilities; the
  report's rounding is far coarser.
