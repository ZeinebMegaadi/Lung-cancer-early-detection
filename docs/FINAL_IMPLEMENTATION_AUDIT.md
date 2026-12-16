# Final implementation audit (2026-12-06)

> **Superseded in part by [PRE_SUBMISSION_AUDIT.md](PRE_SUBMISSION_AUDIT.md)** (same day). That independent audit
> found and fixed 3 bugs (malformed DOCX → 500; snapshot integrity not re-checked before training; a server path in a
> deploy error), and corrected the rare-event report's statistics and its "policy fixed before the comparison" claim.
> Where the two differ, the pre-submission audit is current.

Branch `feature/ml-engineering-completion`. Nothing was committed or pushed. This audit covers the end-of-semester
work: the rare-event study, the website platform and the documentation. It builds on the engineering hardening
recorded in [FINAL_ENGINEERING_REPORT.md](FINAL_ENGINEERING_REPORT.md) (2026-12-04).

## 1. State found before this work (verified by reading the code and files)

| Area | Found | Verdict |
| --- | --- | --- |
| Target | `CANEV_A == 1 & LUNGCAN_A == 1`, lifetime self-report (`data.target_from_codes`) | preserved |
| Cohort and split | 139,527 / 570; train 111,565 / 459; test 27,962 / 111; asserted in `config.EXPECTED` and `data.build_cohort` | matches the brief; preserved |
| Features | final_v1 uses **11 input fields** (39 matrix columns), not the midterm's 38-column table; regional variables excluded | preserved; the difference is now stated on the website |
| Approved model | `lr_reduced@final_v1+8aa1ec783746`, SHA-256 `8aa1ec78…61a2cfe`; held-out test evaluated once on 2026-12-03 (`test_run.json` lock) | preserved byte-identical; test not re-run or re-read |
| Imbalance work | historical E1–E3 (weights, BRF, trees; 5 folds, 38-feature set); final_v1 CV (feature-set ablations, thresholds, calibration) | gap: no calibration evidence for weighting or resampling on final_v1's design, no threshold sweep, no income subgroups, no permutation importance, no regional ablation |
| API | FastAPI `/health`, `/predict`; skops allow-list, SHA-256 check, version guard | preserved and extended |
| Website | Streamlit demo only; no uploads, batch, contributions, training or registry | gap: built |
| Docker / CI | pinned image, read-only artifact mount, CI with lint, tests, Docker smoke and scans | extended (website, evidence files, state volume) |

## 2. What was added or changed

- **`scripts/rare_event_study.py`** → `results/rare_event_v1/` (training rows only): 16 strategies plus the proxy rule
  over final_v1's 25 folds, thresholds chosen in inner folds, a threshold sweep, income/sex/race/age subgroups and
  permutation importance. See [RARE_EVENT_REPORT.md](RARE_EVENT_REPORT.md).
- **`src/lung_cancer_pipeline/uploads.py`**: file sniffing by content; size, zip-bomb, page and row limits; PDF, DOCX
  and TXT text extraction; conservative "Label: value" field extraction with explicit/inferred/ambiguous/invalid/missing
  statuses; dataset validation reusing `predict.validate`, with every excluded row reported.
- **`src/lung_cancer_pipeline/registry.py`**: pending → approved (content-addressed, read-only snapshot) or rejected
  (data deleted); one-at-a-time candidate training with final_v1's procedure on the snapshot only; registry with the
  candidate → evaluated → approved → deployed lifecycle and history; atomic writes.
- **`api/main.py`**: `/api/*` endpoints (see [PLATFORM_GUIDE.md](PLATFORM_GUIDE.md) §7); admin bearer token
  (disabled unless set); 413 size limit; upload errors without internals; the deployed model is swapped only after it
  is verified; the website is mounted at `/`. `/health` and `/predict` are unchanged.
- **`web/`**: an 8-section website (Overview, Performance, Predict, Document, Batch, Contribute, Admin,
  Documentation).
- **`scripts/make_demo_files.py`** → `examples/demo/`: synthetic PDF, DOCX and TXT person documents, batch CSV/XLSX
  with 3 invalid rows, and a labelled training CSV (6,000 rows, 147 synthetic cases).
- **Dependencies:**
  - added `pypdf 7.3.0`, `openpyxl 3.1.5` and `python-multipart 0.0.34` (the last was already in the lock);
  - moved `statsmodels 0.15.0` from the research extra to core (same version);
  - lock and hashed exports regenerated;
  - numerical stack unchanged: scikit-learn 1.9.1, skops 0.16.0, numpy 2.5.4, pandas 3.1.0.
- **Docker:**
  - the image adds `web/`, aggregate evidence files and docs; `/data/state` is a named volume; port bound to
    127.0.0.1; admin token comes from the environment;
  - found and fixed while testing: the API image lacked `python-multipart` and would not start with upload endpoints.
- **Docs:** new RARE_EVENT_REPORT, PLATFORM_GUIDE and this audit; `results/rare_event_v1/README.md`; updated README,
  model card, methodology change log and DEMO_GUIDE.
- **Tests:** `tests/test_platform.py` (24 tests); `conftest.py` isolates platform state in a temp folder.

## 3. Verification (run 2026-12-06)

| Check | Result |
| --- | --- |
| `pytest -ra` (local) | **89 passed, 1 skipped** (the live-container test, which needs `LCP_API_URL`) |
| `pytest -m docker` against the rebuilt container | 1 passed (container scores = local pipeline to 1e-12) |
| Container end-to-end (10 checks) | health = local artifact; prediction = local; website; bundled evidence; figure; docs; PDF extraction; XLSX batch (297 of 300 rows); admin requires a token; contribution stored in the volume: **10/10** |
| Image contents | runs as uid 10001; no `*.csv.gz`, cohort, OOF or test-prediction files; only aggregate evidence (6 final_v1 CSV/JSON files, the rare_event_v1 summaries, figures) |
| `ruff check` / `ruff format --check` | pass / 53 files formatted |
| `uv lock --check`; exports | pass; export bodies identical to the committed requirements files |
| Browser walk-through (Playwright) | Overview, Performance (all blocks and figures), Document (score blocked until reviewed and confirmed), Batch (XLSX), Admin lifecycle (approve → train → approve → deploy → roll back) |
| final_v1 integrity | `lr_reduced.skops` SHA-256 still `8aa1ec78…61a2cfe`; `git status models/` clean; `results/final_v1/{cv,final,test,posthoc,figures}` untouched |
| Rare-event harness | the `lr_unweighted` strategy reproduces final_v1's CV (AP 0.02441 ± 0.00511) |
| Not run | the GitHub CI workflow (needs a push); `scripts/docker_smoke.py` (it rewrites a final_v1 evidence file, so it was replaced by the checks above); report PDF rebuild |

## 4. Acceptance checklist

**Research integrity**

- [x] Midterm objective, target and feature definitions preserved (no change to `config.py`, `data.py`, `model.py`).
- [x] No target leakage: outcome-derived upload columns are refused; identifiers are never features.
- [x] No preprocessing leakage: every fitted step sits inside the pipeline; resampling and calibration happen inside
  training folds (imblearn pipeline, CalibratedClassifierCV).
- [x] Held-out test protected: not read by any new code (`load_cohort` refuses; `test_rows_used: 0`).
- [x] Approved artifacts preserved byte-identical.
- [x] Experiments reproducible: seeds, folds and versions in `run.json`; the harness reproduces final_v1.
- [x] Limitations documented on every page and in every report.

**Machine learning**

- [x] Baselines: majority class, proxy rule, final_v1 LR, plus age-only and age+smoking.
- [x] Rare-event strategies compared, class weighting investigated (5, 20, balanced).
- [x] Resampling: random over- and undersampling tested; SMOTE excluded with a reason.
- [x] CV correct (grouped, stratified, repeated; thresholds in inner folds).
- [x] Threshold analysis: sweep, rule and trade-off.
- [x] Calibration assessed: O/E, intercept, slope, Brier, log-loss, curves, sigmoid and isotonic.
- [x] PR-AUC and recall/precision reported with the prevalence; accuracy secondary only.
- [x] Uncertainty: fold SD, range and SD of repetition means; test bootstrap intervals; Wilson intervals for
  subgroups.
- [x] Feature ablations, including the new regional ablation.
- [x] Fairness assessed where sample sizes allow, with explicit "no conclusion" rows.
- [x] Model selection justified (policy in RARE_EVENT_REPORT §3).

**Platform**

- [x] Website and backend start; approved model loads (verified).
- [x] Manual, document (PDF/DOCX/TXT with review) and batch (CSV/XLSX) prediction.
- [x] Dataset validation, training-data submission, candidate training.
- [x] Evaluation results displayed; promotion protected (admin token, separate approve and deploy, schema check);
  version history.

**Engineering**

- [x] Automated, upload-security and API tests pass; end-to-end demo works (browser and container).
- [x] Docker works.
- [ ] **CI on GitHub: not run** (needs a push, which was not authorised). Every step was run locally.
- [x] Documentation updated.
- [x] No secrets committed: the admin token comes from the environment only, and `.env` is git-ignored.
  `examples/demo/` is synthetic.

## 5. Open items and decisions for the team

1. **Regional features:** +0.0012 AP (19 of 25 folds). *(Corrected 2026-12-15: this item first said the gain
   passed the selection policy narrowly. That policy was set after the results were seen, and the corrected 95%
   interval, -0.0009 to +0.0033, includes zero, so the gain is not established; see docs/FINAL_RESEARCH_QUALITY_AUDIT.md.)*
   Adopting them changes
   the approved feature set, so it needs a new model version validated on new data (NHIS 2024–2025). Not done.
2. **Report PDF** (`docs/report/project_research_report.pdf`) was not rebuilt. The Markdown reports hold the new
   results; the two 2026-12-04 errata still stand.
3. **CI** has to run once on GitHub after you push.
4. **Production hardening** is not in scope: no accounts, rate limiting or TLS, and no ethics approval for real health
   data. See PLATFORM_GUIDE §8.
5. **Document extraction** reads labelled lines only. Free-text clinical notes or scanned PDFs are refused or yield
   "missing" fields; this is by design.
6. **Candidate training** offers only the final_v1 procedure, unweighted LR, which the rare-event study supports.
   Other model families are research-script work, not website buttons.
