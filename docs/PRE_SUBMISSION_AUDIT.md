# Pre-submission audit (independent re-verification, 2026-12-06)

> **Status update:** a completion run later the same day resolved H1, H5 and E5, ran the Docker checks without
> touching the evidence record (H4), and found three further issues. See **§12**. §1–§11 are kept as first written.

Scope: the whole repository on branch `feature/ml-engineering-completion`, working tree, uncommitted. Every claim
below was checked against source code, saved artifacts or a command run during this audit. Earlier summaries,
including `FINAL_IMPLEMENTATION_AUDIT.md`, were not trusted.

The audit scripts are not part of the repository: `audit_numbers.py` recomputes numbers, `audit_api.py` runs 51
adversarial API checks, and `container_check.py` runs 10 Docker checks. Their results are quoted in §8.

Severity: **Critical**, must fix before submission. **High**, should fix before submission. **Medium**, a
worthwhile improvement. **Low**, optional. **[FIXED]** marks findings corrected during this audit (§9 lists every
change).

## 1. Overall assessment

The project is **scientifically defensible for the claim it makes**: survey answers in NHIS 2019–2023 identify adults
who *report* a lifetime lung-cancer history weakly (AP 0.025 against a no-skill 0.004). It does not claim early
detection, diagnosis or future-cancer prediction. It is **technically functional** (91 tests, a working container,
the website exercised end to end) and **reproducible**: every number checked was recomputed from the saved files.
The approved model `final_v1` is byte-identical and the held-out test set was not touched.

The audit found **2 Critical and 6 High problems** in the work added on 2026-12-06. Every finding was in the new code
or the new documents; nothing was wrong with the approved model or its test evaluation.

- **Critical, both fixed:**
  1. The rare-event report claimed its model-selection rule was "fixed before the comparison". It was written after
     the results were seen.
  2. Training did not check that an "immutable" snapshot was unchanged: a tampered snapshot trained successfully.
- **High, fixed:**
  - the statistical reading of the fold comparisons was overstated;
  - a malformed DOCX caused a server error (500);
  - a deploy error exposed a server file path;
  - the smoke-test script pointed at the wrong image tag.
- **High, still open:**
  1. The LaTeX research report (PDF of 2026-12-03) does not describe the rare-event study or the website, and still
     contains the two errata found on 2026-12-04.
  2. CI has never run on GitHub.
  3. The candidate-training workflow cannot show that a candidate is *better for NHIS adults*. It demonstrates a
     governed lifecycle, not a validated model improvement, and must be presented that way.

**Verdict: ready to demonstrate** to a professor, provided the presenter follows §11. It is **not** production
software and must not be described as such.

## 2. Verified facts

| Claim | Evidence | Result |
| --- | --- | --- |
| final_v1 byte-identical | SHA-256 of `lr_reduced.skops` / `lr_full.skops` / `xgb_reduced.skops` = manifest = `test_run.json` lock (`8aa1ec783746…`, `53a18c0096f7…`, `89c0931f5ff0…`); `git diff HEAD -- models/ results/final_v1/{cv,final,test,posthoc,figures}` empty | ✔ |
| Protected evidence not rewritten | last write 2026-12-03 for `test_predictions.csv.gz`, `test_run.json`, `oof_all.csv.gz`, `cohort.csv.gz`, the artifacts | ✔ |
| Held-out test not used by new code | no `allow_test`, `load_cohort("test")` or test-prediction read in `api/`, `web/`, `uploads.py`, `registry.py`, `rare_event_study.py`, `make_demo_files.py`; the website reads only the saved aggregate `test_metrics.csv` / `test_operating_points.csv` | ✔ |
| Cohort and split | training rows reloaded: 111,565 adults, 459 cases, 111,565 unique participants; `cohort_summary.json`: 139,527 / 570; test 27,962 / 111 (recorded lock) | ✔ |
| Pipeline code behaviour | `config`, `model`, `cv`, `predict` AST-identical to HEAD. `metrics`, `final`, `artifacts`, `data` differ only by the 2026-12-04 changes (UTC alias, `strict=True` on equal-length zips, split imports; the version guard and downloader, as documented then) | ✔ behaviour-neutral for final_v1 |
| CV figures reproducible | AP 0.02441 ± 0.00511 from `fold_metrics.csv` = `summary.csv` = manifest; repetition-0 fold APs recomputed from `oof_all.csv.gz` match to 5 decimals | ✔ |
| Report numbers | `scripts/verify_report_numbers.py` (read-only): **14/14 match**, exit 0 | ✔ |
| Rare-event harness | `lr_unweighted` reproduces final_v1's CV exactly; nested CV had selected C = 0.1 in **25/25** folds, so fixing C = 0.1 is not a leak | ✔ |
| Rare-event folds | `cv.folds_for("all")`, i.e. final_v1's 5 × 5 grouped folds; thresholds from 3 inner grouped folds of the outer-training part only | ✔ |
| Resampling only in training folds | imblearn `Pipeline`: samplers act only in `fit`; `predict_proba` on validation rows bypasses them | ✔ |
| Fold-specific preprocessing | every strategy is a pipeline refitted per fold (imputer, one-hot, scaler) | ✔ |
| Calibration without validation leakage | `CalibratedClassifierCV(cv=3)` fitted inside `fit` on outer-training rows only | ✔ |
| Slope and O/E consistent | every strategy uses `metrics.calibration`, as final_v1 does | ✔ |
| Threshold sweep training-only | built from final_v1's training OOF predictions; frozen threshold 0.00975 → recall 0.601, precision 0.020, 12.3% flagged | ✔ |
| "≤ 10 of 25 folds" | maximum among imbalance strategies is 10 (XGBoost + isotonic); the regional ablation (19) is a feature ablation | ✔ wording made explicit |
| Regional +0.0012, 19/25 | recomputed: +0.00120, 19 wins; same folds and C; 3 numeric columns median-imputed inside the pipeline; exactly **20** distinct values (4 regions × 5 years) | ✔ |
| Income subgroup recall | recomputed: high 0.434 (122 cases), low 0.706, middle 0.641, below poverty 0.616 | ✔ |
| Test numbers quoted in the docs | AP 0.0249, ROC-AUC 0.867, slope 1.05, O/E 0.97; frozen threshold: recall 0.622, precision 0.020, 12.4% flagged; proxy 0.667 / 0.012 / 21.8% | ✔ |
| Target wording | every current document, API text, website and Streamlit page says self-reported lifetime history, not diagnosis, screening, early detection or future risk | ✔ |
| 38 vs 11 features | "38" appears only in the dated midterm changelog and in sentences that contrast it with the 11 inputs; the final LaTeX report labels the midterm population (149,928) as pre-correction | ✔ |

## 3. Scientific issues

| # | Severity | Finding | Status |
| --- | --- | --- | --- |
| S1 | **Critical** | `RARE_EVENT_REPORT.md` §3 said the selection policy was "fixed before the comparison". Its numeric threshold (about 0.001 AP) was chosen after the fold results were seen, so the claim was false, and it framed the regional result as "narrowly passing" a pre-specified rule. | **[FIXED]** §3 now says post hoc; §7 drops "passes the policy" |
| S2 | High | **Candidate evaluation is not an independent validation for the intended population.** A candidate is trained and tested on one random 80/20 split of the uploaded snapshot. final_v1 is scored on the same 20%, but there is no common, untouched benchmark from NHIS adults. A candidate can therefore "beat" final_v1 on its own data (the synthetic demo shows 0.092 vs 0.058) and still be worse for NHIS adults. Labels are only checked for 0/1 coding; their meaning ("ever told by a doctor") is the submitter's word. | Bootstrap intervals for AP and for the paired difference **[FIXED: added]**. PLATFORM_GUIDE now says approve/deploy "demonstrate a governed lifecycle; they do not validate a better model". **To be valid**, promotion needs a fixed, pre-registered benchmark scored once for both models, for example NHIS 2024–2025. Not implemented. |
| S3 | Medium | Snapshot splits rely on one row per person. Identifiers are dropped before storage, and duplicate *identifiers* are refused only when an id column exists. A dataset without ids could put the same person in both the candidate's train and test parts. | Documented here; fix: require an id column for contributions, or keep a salted hash of it for grouping |
| S4 | Medium | **Regional ablation.** Exploratory and post hoc. The corrected interval includes 0, and the variables are 20 region-year values (one is an ecological outcome rate). With about 265 cases, the 2024–2025 temporal set could not detect a 0.001 difference either. Cancer-registry incidence for 2024–2025 is published with a lag, and its availability must be checked before it can be used. | Report updated: "do not pursue as a candidate"; exploratory pre-registration only if the team insists |
| S5 | Medium | The final LaTeX report still contains the two 2026-12-04 errata (10/20 split of undeterminable cases; miscalibration attributed to linear age). | Open (see H1 in §9) |
| S6 | Low | The frozen threshold comes from the final model's OOF procedure, while the subgroup and sweep tables apply it to the nested-CV OOF predictions. The two are nearly identical (recall 0.601 vs 0.608) and both are training-only. | Documented |

## 4. Statistical issues

| # | Severity | Finding | Status |
| --- | --- | --- | --- |
| T1 | High | **Fold "wins" were read as evidence.** The 25 folds are 5 repetitions of the same 111,565 rows, so wins are not independent. With the Nadeau–Bengio correction (variance × (1/25 + 0.25)), **every** paired AP difference from unweighted LR has a 95% interval that includes 0, including the regional one. | **[FIXED]** Report §4 and §7, model card, methodology and website note |
| T2 | High | **"No meaningful improvement" was too strong for the tree models.** The interval upper bounds are +0.0003 to +0.0013 AP for the LR variants (no meaningful gain is plausible), but up to +0.0040 for the forests and XGBoost (a gain of about 16% of AP is not excluded), although all 5 of their repetition means are negative. The supported statement is "no evidence of improvement". The decisive evidence against weighting and resampling is calibration: log-loss is worse, with intervals far from 0 (for example balanced LR +0.454 [0.445, 0.462]). | **[FIXED]** wording |
| T3 | Medium | Hyperparameters were not re-tuned per strategy: C fixed at 0.1, untuned forests and XGBoost. The ranking conclusion is conditional on these settings. Historical E2 (nested tuning, 38-feature set) supports the same conclusion. | **[FIXED]** stated in the report |
| T4 | Medium | The isotonic calibrator was described as fitted on "about 245 cases". With 3-fold `CalibratedClassifierCV` on about 367 outer-training cases, each base model sees about 245 cases and each calibrator only about 122. | **[FIXED]** |
| T5 | Medium | Subgroup intervals (Wilson, repetition 0) describe sampling of OOF predictions only: unweighted, ignoring the survey design and model refitting, across 19 groups without multiplicity adjustment. The high- vs low-income recall gap (0.43 vs 0.71, non-overlapping) is the only contrast that clearly holds, and it is descriptive. | Documented; no fairness claim is made |
| T6 | Low | §2 of the report said "every probabilistic model" flags nobody at 0.5. The weighted and resampled models flag many. | **[FIXED]** |
| T7 | Low | DEMO_GUIDE said precision "never gets far above 0.03". The sweep reaches 0.09 at threshold 0.1, where recall is 0.002. | **[FIXED]** "at or below about 0.03 wherever recall is above 10%" |
| T8 | Low | The majority-class model's decision metrics (recall 0.20, 20% flagged) are artifacts of a constant score but were displayed on the website. | **[FIXED]** blanked, with an explanation |

## 5. Software engineering issues

| # | Severity | Finding | Status |
| --- | --- | --- | --- |
| E1 | **Critical** | **Snapshot immutability was not enforced.** Training read `snapshots/<sha>/data.csv` without re-hashing it. A deliberately altered snapshot trained successfully (adversarial check). | **[FIXED]** `train_candidate` verifies the SHA-256 and refuses; regression test `test_tampered_snapshot_is_never_trained` |
| E2 | High | A malformed DOCX (bad XML) raised an uncaught `ParseError`, giving HTTP 500. | **[FIXED]** returns 400; test added |
| E3 | High | `scripts/docker_smoke.py` inspected image `:1.0.0`, but compose builds `:1.1.0`. | **[FIXED]** tag updated. The script was **not run**: it overwrites `results/final_v1/verification/docker_smoke.json`. Re-running it is the documented way to record a new image, but it replaces the 2026-12-04 record, which is a team decision. |
| E4 | High | CI (`.github/workflows/ci.yml`) has never run on GitHub. Every step was run locally. | Open: needs a push (not authorised) |
| E5 | Medium | A training job interrupted by a server restart stays `running` forever: status is a JSON file, while the lock lives in memory. The admin page keeps polling it. | Open. Fix: mark stale `running` jobs as `failed` at start-up |
| E6 | Medium | The training lock and the model swap are per-process. With several uvicorn workers, two jobs could run and workers could serve different models. The Dockerfile runs one worker. | Documented; use a file lock and a single worker |
| E7 | Low | A job that fails after `artifacts.save` but before registration leaves an unregistered candidate folder. It cannot be deployed (not in the registry). | Acceptable |
| E8 | Low | `artifacts.load` accepts candidates whose manifest records only scikit-learn/skops versions (numpy and pandas are recorded but not enforced), the same as for final_v1. | Acceptable |
| E9 | Low | Starlette deprecation warning for `httpx` in the test client (existing). | Acceptable |
| E10 | Medium | The two UI changes made in this audit (blanked majority row; AP-difference and CI rows in the experiment report) were not re-checked in a browser: the browser connection closed. The JavaScript is syntactically trivial, and the API data are tested. | **Check visually before the demo** |

**Promotion and rollback, verified:**

- **Order of a deploy:** the artifact is verified first (hash, allow-list, versions, schema), then the registry is
  written atomically, then the in-memory model is swapped.
- **A corrupted candidate is refused (409)**, and the baseline keeps serving.
- **Rollback to final_v1 is always allowed** and worked through the UI and the API. final_v1's files are never
  written, and the container mounts them read-only.
- **A failed job never registers or deploys anything.**

## 6. Security issues

Context: a **local academic demonstration**. The port is bound to 127.0.0.1; the admin token comes from an
environment variable; administration is disabled (503) without a token of at least 16 characters. **It is not
production-ready and must not be called so.**

| Test (adversarial script, real artifact) | Result |
| --- | --- |
| Missing, incorrect or non-Bearer token on list, approve, train, deploy (15 combinations) | 401 every time ✔ |
| Container without a token | admin endpoints 503 ✔ |
| Oversized upload (6 MB) | 413 ✔ |
| Wrong MIME (XLSX sent as text/csv); binary renamed `.txt`; random bytes named `.pdf`; unsupported `.png`; header-only and malformed CSV | content-sniffed: scored, or 400 ✔ |
| Malformed DOCX | was 500 → **[FIXED]** 400 |
| ZIP expansion (DOCX that unpacks to > 50 MB) | refused (test) ✔ |
| Path traversal: `../` in the filename; `..%2F` in figure, doc, contribution, job and static paths | 404/401/422, nothing served ✔ |
| Uploaded values in logs (sentinel values, demo document, batch) | absent ✔ |
| State paths in logs | absent ✔ |
| Temporary files: 3.4 MB upload (spooled to disk by Starlette) | none left afterwards ✔ |
| Error messages: deploy of a damaged artifact | exposed a full server path → **[FIXED]** generic 409. Failed jobs now show only our own messages |
| Secrets | none in tracked or untracked files; only the test and demo placeholder tokens |

| # | Severity | Finding |
| --- | --- | --- |
| X1 | Medium | The 413 check relies on `Content-Length`. A chunked upload is fully spooled by Starlette before the 5 MB read limit applies. Fine locally; production needs a proxy body limit. |
| X2 | Medium | The public `POST /api/contributions` writes to disk. It is bounded at 20 pending items of at most 5 MB each, but there is no rate limiting or authentication. |
| X3 | Low | The demo token `demo-admin-token-change-me` is published in DEMO_GUIDE. That is acceptable only because the service binds to 127.0.0.1. |
| X4 | Low | pypdf could be slow on crafted PDFs. There is no parse timeout; the page and size limits are the only guards. |
| X5 | Info | Not provided: accounts, TLS, CSRF (not needed: bearer header, not cookies), audit logging. No ethics approval, data-protection basis or clinical authorisation exists. The documents say so. |

## 7. Academic presentation issues

| # | Severity | Finding | Status |
| --- | --- | --- | --- |
| P1 | High | The research report PDF (`docs/report/project_research_report.pdf`, 2026-12-03) is what a professor reads, and it contains none of the 2026-12-06 work: rare-event study, website, regional ablation, income subgroups. It also has the two errata (S5). `pdflatex` (MiKTeX) is installed, so it can be rebuilt. | Open: team decision. Suggested: one new section ("Rare-event strategies and platform", 2 tables from `results/rare_event_v1/`) plus the errata, then `python docs/report/build.py` |
| P2 | High | Present the candidate lifecycle as **governance**, not as model improvement (S2). Say explicitly that the synthetic candidate's higher AP on its own synthetic data means nothing. | Docs fixed; the presenter must say it |
| P3 | Medium | `FINAL_IMPLEMENTATION_AUDIT.md` overstated some points: "only 5 aggregate files"; no mention of the post hoc policy. | **[FIXED]** banner pointing here; file count corrected |
| P4 | Low | The data-dictionary page shows the midterm clean dataset (including COPD, BMI and regional columns), not only the 11 model inputs. It is labelled "midterm clean dataset". | Acceptable; say so if asked |
| P5 | ✔ | Class imbalance is explained on the Overview (99.59% "always no"), and accuracy appears only as a secondary column. Calibration limits (age bands; sample scale) and subgroup limits ("< 20 cases: no conclusion") appear on the website, model card and report. No fairness or clinical claim was found. | — |

## 8. Tests and exact results (this audit, 2026-12-06)

| Command / check | Result |
| --- | --- |
| `pytest -q` (local, after fixes) | **91 passed, 1 skipped** (the live-container test, which needs `LCP_API_URL`). `tests/test_platform.py`: 26 passed (24 + 2 new regression tests) |
| `pytest -m docker` against the rebuilt image | **1 passed** (container score = local pipeline, ≤ 1e-12) |
| Container checks (`container_check.py`, rebuilt image) | **10/10**; uid 10001; `/models` read-only; no participant-level file in the image |
| Adversarial API audit (`audit_api.py`) | before fixes **48/51**: malformed DOCX → 500; tampered snapshot trained; server path in deploy error. After fixes **48/48 applicable** (the damaged-candidate deploy case moved into pytest) |
| `scripts/verify_report_numbers.py` | **14/14 match**, exit 0 |
| `ruff check .` / `ruff format --check .` | all passed / 55 files formatted (3 files reformatted during the audit: `registry.py`, `test_platform.py`, `docker_smoke.py`) |
| `uv lock --check`; requirement exports | exit 0; export bodies identical to the committed files (headers embed the output path) |
| `git diff --check` | clean |
| Relative Markdown links (README, `docs/*.md`, `results/rare_event_v1/README.md`) | 0 broken once this file exists |
| `docker build` | success |
| Not run | the GitHub CI workflow (needs a push); `scripts/docker_smoke.py` (rewrites protected evidence; E3); the report PDF build (P1); a browser re-check of the 2 UI edits (E10) |

## 9. Required corrections

Done during this audit (all code changes have tests):

1. `RARE_EVENT_REPORT.md`:
   - policy labelled post hoc (S1);
   - Nadeau–Bengio intervals and "no evidence of improvement" (T1, T2);
   - tuning caveat (T3);
   - isotonic case counts (T4);
   - accuracy wording (T6);
   - regional uncertainty and a revised recommendation (S4).
2. `registry.train_candidate`: snapshot SHA-256 verified before training (E1); bootstrap 95% intervals for the
   candidate's AP and for its paired AP difference (S2); non-`ValueError` job errors hidden.
3. `uploads.text_of`: malformed DOCX → `UploadError`/400 (E2).
4. `api/main.py` deploy: verification failures → generic 409, and the path goes to the server log only.
5. `scripts/docker_smoke.py`: image tag `1.1.0` (E3).
6. `web/app.js`: majority-class decision metrics blanked; repeated-CV caveat added; experiment report shows the
   intervals (T8, S2).
7. `PLATFORM_GUIDE.md` (what candidate evaluation is not), `DEMO_GUIDE.md`, `model_card.md`, `methodology.md` and
   `FINAL_IMPLEMENTATION_AUDIT.md` updated accordingly.

Still required before submission:

| # | Severity | Action | Owner decision needed? |
| --- | --- | --- | --- |
| H1 | High | Add the rare-event study and platform to the LaTeX report, fix the two errata, rebuild the PDF (P1, S5) | yes: the report is a team document |
| H2 | High | Push the branch so CI runs once; fix anything runner-specific (E4) | yes: you have not authorised a push |
| H3 | High | When presenting, frame candidate training as a governed lifecycle demo (S2, P2) | no |
| H4 | Medium | Re-run `docker compose up -d --build` and then `scripts/docker_smoke.py`, accepting that it replaces the 2026-12-04 smoke record (E3) | yes |
| H5 | Medium | Open the Performance and Admin pages once in a browser (E10) | no |

## 10. Optional improvements

- **Medium:** mark stale `running` jobs as failed at start-up (E5). Require an id column, or keep a salted hash of it,
  for contributions so that snapshot splits can group by person (S3).
- **Medium:** put a fixed benchmark behind promotion, scored once for candidate and deployed model; without it,
  promotion stays a governance demo (S2).
- **Medium:** in production, a body-size limit at a proxy, rate limiting, accounts and TLS (X1, X2).
- **Low:** a parse timeout for PDFs (X4); enforce numpy/pandas versions for candidates (E8); replace the demo token
  before any exposure (X3).
- **Not recommended:** pursuing the regional features as a candidate (S4).

## 11. Prioritised final-submission checklist

1. ☐ **H1** Update and rebuild the research report PDF (rare-event section, platform paragraph, two errata).
2. ☐ **H2** With your authorisation, commit and push; confirm the three CI jobs pass.
3. ☐ **H5** Run the site locally: Performance (strategy table, majority row blank) and Admin (experiment report with
   intervals).
4. ☐ **H4** Optionally re-run `docker_smoke.py` against the compose stack and keep the new record.
5. ☐ Rehearse `DEMO_GUIDE.md` "Website demo". Say:
   - (a) the target is a self-reported lifetime history;
   - (b) accuracy is meaningless here (99.59%);
   - (c) no imbalance strategy shows a statistically distinguishable AP gain, and weighting ruins calibration;
   - (d) the candidate lifecycle is governance, not validation;
   - (e) subgroup groups with fewer than 20 cases support no conclusion.
6. ☐ Do **not** run `evaluate-test`, `cv` or `train` against the real root; do not commit `data/raw/nhis/*20csv.zip`
   unless the team decides to (public CDC files, untracked).
7. ☐ Before committing, keep `var/` and `.env` out of Git (already ignored), and keep `examples/demo/` (synthetic).

## 12. Completion run (later on 2026-12-06)

Every claim below comes from a command run in this session.

**Resolved since §1–§11**

| Item | Result |
| --- | --- |
| **H1** report | `python docs/report/build.py`: success. **52 pages, 0 undefined references or citations, 0 missing number keys.** One overfull box (10.7 pt, `03_data.tex` lines 50–52) predates this edition. Erratum 1 is corrected: the undeterminable split is 10/20 instead of 7/23, recomputed in `build.py` from the cohort's diagnosis-timing columns with the current `data.cohort_summary` rule, and the stale `cohort_summary.json` is left as it is. Erratum 2 (linear-age attribution) is corrected in §9.3 and §11. Added: §13 rare-event strategies, §14 platform, Appendix A "Corrections in this edition", plus executive-summary and conclusion items. §12 no longer calls the 2026-12-03 `pytest.xml` the "latest run". `verify_report_numbers.py`: **14/14**. Pages 12, 27, 40–44 and 48 were rendered (pdftoppm) and inspected; one formatting defect was fixed (integer fold counts). The PDF is newer than every source file. |
| **H5** browser | Playwright (Chromium) against a local server with a fresh state folder. **Performance:** the majority-class decision cells are blank; values equal the saved CSVs; the repeated-CV caveat is visible; all figures load. **Admin:** no token gives a prompt; a wrong token gives "administrator token required"; the empty state, contribution, approval, training and experiment report (AP 0.092, 95% 0.067–0.150; difference 0.033, 95% −0.025 to 0.096) all work, as do approve → deploy (header changes) → roll back, and the history. **Document:** scoring stays blocked until the ambiguous field is filled *and* the review box is ticked. |
| **H4** Docker | `scripts/docker_smoke.py` cannot write elsewhere, so it was **not run** and **not changed**. A scratchpad copy that differs only in its output folder ran against `docker compose up -d --build` (image `sha256:7aa69f58d0f0…`): **11/11**, maximum difference from the local pipeline 2.1e-17. The protected record's hash is unchanged. Extended checks 10/10; `pytest -m docker` 1 passed; uid 10001; `/models` read-only; bound to 127.0.0.1; no participant-level files. Stack and volume removed. **Proposed, awaiting authorisation:** an optional `--out PATH` argument for `docker_smoke.py`, with the default unchanged. |
| **E5** stale jobs | **[FIXED]** `registry.recover_interrupted_jobs()` runs at start-up; test added. |
| Candidate report | **[FIXED]** The Admin page text now states that the evaluation is exploratory, that the bootstrap is conditional and unweighted, that repeated uploads cause adaptive overfitting, and "governance, not validated improvement". The report's §14.3 says the same. |
| Intervals file | `results/rare_event_v1/paired_nadeau_bengio.csv` now holds the corrected intervals (`--paired-only` mode; nothing refitted; `fold_metrics.csv` unchanged). |

**Found in this run**

| # | Severity | Finding | Status |
| --- | --- | --- | --- |
| N1 | Medium | The Admin page printed the literal text "null" in its empty state: `replaceChildren(null)` inserts `"null"`. The same pattern sits in several error paths. | **[FIXED]** once, where every call goes through (`web/app.js`); browser-verified |
| N2 | Medium | Browsers reused a cached `app.js` after an update. This was observed during verification: the old script kept running. | **[FIXED]** site files are sent with `Cache-Control: no-cache` (ETag revalidation); test added |
| N3 | Medium | The five NHIS 2019–2023 public-use raw zips (`data/raw/nhis/adult19–23csv.zip`, about 22 MB) **are already tracked in Git** (committed before this work), and `.gitignore` does not exclude `*.zip`. They are public CDC files, not participant-identifying beyond public release, but they are raw data in the repository. | Team decision. Do not rewrite history without agreement; the untracked 2020 linkage zips stay excluded |

**Methodological review (Phase 1), verified behaviour vs recommendation**

- **Holdout reuse.** *Verified:*
  - a snapshot is content-addressed: identical bytes give the same snapshot, the same seeded split and the same
    result;
  - re-ordered or edited copies create new snapshots whose test parts overlap;
  - `GET /api/models` (public) shows each candidate's snapshot test AP;
  - nothing counts or limits repeated evaluations.

  *Recommendation (documented in the report §14.3, PLATFORM_GUIDE and the Admin page):* treat snapshot evaluation as
  exploratory, never claim improvement from it, and require a fixed, independently governed benchmark scored once for
  both models before any such claim. The held-out test set must not be reused for this.
- **Identity and grouping.** *Verified:* an identifier column is optional. When it is present, duplicate ids block
  training; the id is then dropped and never stored. Splits are row-level. *Consequence:* a person repeated without an
  id could fall on both sides of the split and inflate the score. *Recommendation (future design decision, not
  improvised):* require an id for contributions where repeats are possible and split by a salted hash of it. That
  changes the input contract and needs a privacy decision.
- **Uncertainty.** *Verified:*
  - the candidate intervals are a stratified row bootstrap on the snapshot's test part, with the models fixed and no
    weights, strata, PSUs or repeat adjustment;
  - the rare-event intervals are Nadeau–Bengio corrected for repeated CV, conditional on this sample and unweighted;
  - final_v1's test report has row and PSU-cluster bootstrap intervals, still not a full design-based analysis.

  None of these describe population-level uncertainty under the NHIS design, and the documents now say so.
- **Promotion semantics.** *Verified:* approve and deploy are separate admin actions with artifact re-verification and
  rollback. *Documented everywhere* (report §14.3, PLATFORM_GUIDE, Admin page, DEMO_GUIDE): governance, not validated
  improvement.
- **Other open items, classified.**

  | Item | Classification |
  | --- | --- |
  | Single-process lock and model swap (E6) | acceptable documented limitation (one worker) |
  | Chunked-upload body limit (X1) | future production requirement |
  | Rate limiting on contributions (X2) | future production requirement |
  | PDF parse time (X4) | acceptable limitation (page and size caps) |
  | numpy/pandas not enforced on load (E8) | acceptable; scikit-learn/skops are enforced |

**CI readiness (not pushed)**

- **Jobs.** test (Ubuntu 24.04, Python 3.13 only, `uv sync --locked`, export drift, ruff lint and format, optional
  cohort build from the committed public zips plus CDC downloads, pytest); docker (build, curl smoke test, non-root
  check); security (pip-audit, gitleaks over the history). Permissions `contents: read`; no secrets needed.
- **Held-out data.** The real-data tests read the test split only for cohort counts and train/test overlap (existing
  integrity tests). Participant-level predictions are not in Git, so CI cannot read them.
- **Local equivalents run:**
  - `uv sync --locked --all-extras` ok;
  - exports regenerated with the CI commands;
  - `uv lock --check` exit 0;
  - ruff check passed; ruff format: 55 files formatted;
  - `pytest -ra`: **92 passed, 1 skipped**;
  - `pip-audit` (hashed `requirements.txt`): **no known vulnerabilities**;
  - gitleaks (pinned image, `dir` mode over the 269 text files that would be committed): **no leaks**;
  - `git diff --check` clean (CRLF→LF notices only).
- **After an authorised push,** expect the three jobs to pass. The cohort step may be skipped if CDC is unreachable;
  it is `continue-on-error` and the data tests then skip.

**Protected evidence.** The 56 files under `models/final_v1/` and `results/final_v1/` are byte-identical before and
after this run (full-tree SHA-256 comparison):

| Artifact | SHA-256 |
| --- | --- |
| `lr_reduced.skops` | `8aa1ec78…61a2cfe` |
| `lr_full.skops` | `53a18c00…fff61a74` |
| `xgb_reduced.skops` | `89c0931f…6ea4f29f205` |

The test evidence timestamps are still 2026-12-03, and `docker_smoke.json` is still 2026-12-04.
