# Final handoff audit: scientific corrections, API hardening, reproducibility

Date: 2026-12-15. Branch `feature/ml-engineering-completion` (HEAD `40579c3`), with a large set of uncommitted and
untracked changes from earlier audits. **Nothing was committed, pushed, published online or deployed.** Earlier
audit records were not overwritten. Where an earlier statement is corrected, a dated note was added next to it.

## 1. State found (Phase 0)

| Area | Found | Verdict |
| --- | --- | --- |
| final_v1 artifacts | `models/final_v1/` identical to HEAD; 3/3 SHA-256 match their manifests | intact |
| Held-out test | `results/final_v1/test/` identical to HEAD; `load_cohort("test")` raises `PermissionError` | intact |
| Evidence record | `results/final_v1/verification/docker_smoke.json` differs from HEAD: a re-run on 2026-12-04, 11/11 passing, only the image id and timestamps changed. It predates this session. | kept as found; script fixed (§4) |
| Tests | 126 passed, 1 skipped at the previous audit | see §6 |
| API | conservative upload handling (content sniffing, zip-expansion cap, row/page caps, identifier and outcome columns ignored), strict validation, constant-time admin token, admin off by default, no client-supplied model paths, generic 500s | sound. Gaps below |
| Docker | never run in the previous audit (daemon unavailable) | verified this time (§5) |
| CI workflow | lint, tests, Docker smoke, pip-audit, gitleaks; never observed running on GitHub | unverified on GitHub |
| References | 17 entries checked earlier today; the other 13 not rechecked; claim support not checked | §3 |
| Temporal protocol | covered metrics and the design split, but not success criteria, income/never-smoker outcomes, missing-data rules or the untouched list | completed (§7) |
| Untracked root files | `CHANGES_PLAN.md`, `report.pdf`, `report_plain_check.txt`, `__pycache__/` | not touched; owners decide |

### Scientifically misleading or overconfident (found)

1. **"Not a sample-size artefact" / "not sample-size driven"** (income gap) appeared in:
   - report §8.4 ("so it is not a small-sample artefact");
   - `results/experimental_v4/README.md`;
   - `docs/FINAL_RESEARCH_QUALITY_AUDIT.md`.
   The argument was that the gap appears in 24 of 25 folds and all 5 repetitions. Those repetitions re-score the
   same 122 high-income cases, and 89% of them get the same flag every time. That is robustness to the split, not
   independent replication.
2. The model card said high-income adults get lower risks **"because fewer of them report the outcome"**. The rare
   event report said the model flags lower-income adults **"because they smoke more and report more conditions"**.
   Both describe the model's arithmetic in causal-sounding language.
3. The 65–74 under-prediction was reported without noting that it depends on weighting. It does (§2.2).
4. The introduction's two epidemiological claims cited sources whose abstracts do not state them (§3).
5. The prediction response did not say that **a low score does not rule out disease**. For never-smokers (2 of 83
   cases flagged) this matters most.

### Technically fragile (found)

1. `scripts/docker_smoke.py` **overwrote** `results/final_v1/verification/docker_smoke.json` (protected evidence).
2. **Starlette spools multipart uploads over 1 MB to a temporary file**, so "uploads are never written to disk" did
   not hold for files of 1–5 MB.
3. Uploads sent without `Content-Length` (chunked) bypassed the size guard until parsing.
4. Unexpected exceptions returned plain-text 500s, not the JSON `{"detail"}` shape of every other error.
5. There was no CORS configuration, so a separately hosted frontend could not call the API.
6. The registry builder silently re-hashed a changed source on rebuild. The test then compared against the new hash,
   and the change went unnoticed.
7. Two untracked scripts (`experimental_v3.py`, `rare_event_study.py`) were not `ruff format`-clean, so CI's format
   step would fail.

## 2. Scientific corrections (Phase 1–2)

### 2.1 Every reported subgroup number recounted

`scripts/subgroup_uncertainty.py` (new; training rows only; saved OOF predictions; frozen threshold; nothing
fitted) recounts the brief's numbers and compares them with the registry. **20/20 match**
(`results/subgroup_uncertainty_v1/recount_checks.csv`):
- income cases 73/119/145/122, recall 0.62/0.71/0.64/0.43;
- never-smokers 2/83;
- age bands 14/99/159/186 cases, O/E 0.41/1.09/1.20/0.92;
- 5 race/ethnicity groups under 20 cases;
- high-income cases per validation fold 25/24/26/20/27.

The comparison uses the frozen threshold 0.009752910401242721 and final_v1's saved fold assignment, which is
asserted against `oof_all.csv.gz`.

### 2.2 Dependence structure and design

| Statistic | Rows independent | PSU-cluster bootstrap | Weighted | Bonferroni (4 groups) |
| --- | --- | --- | --- | --- |
| High − other income recall | −0.22 (−0.32, −0.12) | (−0.32, −0.14) | −0.18 (−0.29, −0.08) | (−0.35, −0.09) |
| Never-smoker recall | 0.02 (0.01, 0.08) | (0.00, 0.06) | 0.07 (0.00, 0.16) | – |
| O/E 18–49 (14 cases) | 0.41 (0.23, 0.69) | (0.21, 0.62) | 0.32 (0.15, 0.52) | – |
| O/E 65–74 | 1.20 (1.02, 1.40) | (1.02, 1.38) | 1.18 (0.97, 1.40) | – |

Interpretation, now written in the documents:
- The income gap and the under-50 over-prediction hold under every interval.
- The 65–74 under-prediction is not robust to weighting.
- All the intervals hold the fitted models fixed. The comparisons are post hoc.
- No cause is established, and nothing here is a fairness verdict.

### 2.3 Where the corrected wording now appears

| Topic | Updated in |
| --- | --- |
| Income (repetitions ≠ replication; design-aware intervals; no cause) | report §8.4, §10.5, §11 and App. A (new correction item); model card; README; RARE_EVENT_REPORT; DEMO_GUIDE; API `limitations_post_freeze`; dated notes in `experimental_v4/README.md` and `FINAL_RESEARCH_QUALITY_AUDIT.md` |
| Age bands (14 cases; persistence ≠ precision; O/E defined; not a bias verdict; no recalibration; needs new data; 65–74 not robust to weighting) | report §7.2 (new paragraph) and §11; API limitations |
| Never-smokers (low score never rules out disease) | report §8.4; model card; README; DEMO_GUIDE; API `limitations` on every score; website result card |
| Race/ethnicity (exploratory, unweighted, no merging, under-20 groups not assessed) | report §8.4; API limitations |
| Permutation importance ("predictive reliance"; correlated inputs understate shared information) | report §8.3 |
| Survey design | new `docs/STATISTICAL_LIMITATIONS_AND_SURVEY_DESIGN.md`. The 2020 `WTSA_P` handling, the division of weights by 5, strata/PSU retention and the weighted metrics were checked in the code and found as documented |

The procedure was also checked:
- **Permutation importance** shuffles each input within each validation fold of the fitted fold model (5 shuffles),
  with Nadeau–Bengio intervals over the 25 folds.
- **Feature distributions:** ever-smoking among all training adults is 0.43 below poverty and 0.32 high income.
  Among cases it is 0.82–0.83 against 0.71.

A test (`tests/test_results_registry.py`) now rejects the phrases "not a small-sample/sample-size artefact" and "not
sample-size driven" in current documents.

## 3. References (Phase 3)

See [REFERENCE_VERIFICATION_AUDIT.md](REFERENCE_VERIFICATION_AUDIT.md).
- 30/30 entries have verified metadata, and 21 DOIs resolve correctly (Crossref).
- 1 correction (`uscs`, earlier today).
- 27 cited keys all resolve. 3 entries are uncited and left in place.
- Claim support was checked against PubMed abstracts for the introduction. `siegel2024` and `usdhhs2014` abstracts do
  not state the claims they support, so `uspstf2021`, whose abstract does, was added as a co-citation.

## 4. API changes (Phase 4)

| Change | Why | Test |
| --- | --- | --- |
| Every score carries `model_name`, `research_only: true` and a fixed `limitations` list, including "a score below the threshold does not rule out lung cancer"; batch responses too | research-only framing in the response itself | `test_api.py` (field set), `test_api_handoff.py` |
| One scoring function `_score` for all prediction routes | no divergent paths | determinism and batch = single test |
| `MultiPartParser.spool_max_size` raised to the request limit | uploads stay in memory | – (framework setting; documented) |
| 411 for multipart requests without `Content-Length` | size guard cannot be bypassed by chunked uploads | `test_upload_without_content_length_is_refused`; Docker check |
| JSON 500 handler, logging the exception type only | consistent error shape, no internals | `test_unexpected_error_has_the_json_error_shape` |
| Optional CORS (`LCP_CORS_ORIGINS`), off by default | separate frontend | `test_no_cross_origin_access_by_default` |
| OpenAPI tags on all 25 routes | usable `/docs` | `test_openapi_groups_routes_and_documents_the_response` |
| Admin disabled with no or short token | already so; now tested | `test_admin_disabled_without_a_configured_token` |
| `docker_smoke.py` writes to `results/docker_smoke/` (or `--out`) and refuses `results/final_v1/` | protect evidence | run: exit 1 with the refusal message |
| Registry builder refuses a source whose hash changed, unless `--accept-changed-sources` is given | fail loudly | `test_rebuild_refuses_a_changed_source_unless_accepted` |

Unchanged on purpose:
- route names and status codes;
- admin lifecycle logic;
- the model, threshold and preprocessing.

Lifecycle operations (approve, deploy, rollback) were **not executed**. The only admin call was a read
(`GET /api/contributions`) against a throw-away container.

## 5. Docker (Phase 6): verified locally

Docker Desktop was started on this machine (engine 29.1.5). The image built, the container became healthy, and the
11-check smoke test passed with `docker run` and with `docker compose`. Every additional check passed: invalid
input, admin 503/401/200, registry, batch, document, wrong type, chunked upload, non-root user, read-only model mount,
clean stop. The frozen artifact hashes were unchanged afterwards. Full table:
[DOCKER_DEPLOYMENT.md](DOCKER_DEPLOYMENT.md). GitHub CI has **not** been observed running.

## 6. Tests and verification (Phase 7): commands and actual results

| Check | Command | Result |
| --- | --- | --- |
| Lint | `ruff check .` | All checks passed |
| Format | `ruff format --check .` | all files formatted (after formatting 2 untracked scripts, see note) |
| Full suite | `pytest -ra --junitxml=results/handoff_audit/pytest.xml` | see `results/handoff_audit/pytest_output.txt` (final run recorded in §9) |
| Container test | `LCP_API_URL=http://127.0.0.1:8001 pytest -m docker` | 1 passed |
| Report numbers | `python scripts/verify_report_numbers.py` | 14/14 match |
| Artifacts | SHA-256 vs manifests | 3/3 match; `git diff HEAD -- models/final_v1` empty |
| Lock | `uv lock --check`; `uv export` vs requirement files | lock current; exports identical apart from the header comment naming the output path |
| Registry | rebuild + `tests/test_results_registry.py` | 442 values, 33 sources; tests pass |
| Website script | `node --check web/app.js` | ok |

Skipped tests:
- **The live-container test** needs `LCP_API_URL`. It was run separately against the container and passed.
- **`requires_data` tests** run on this machine because the cohort exists. They skip on a fresh clone.

Note on formatting: `scripts/experimental_v3.py` and `scripts/rare_event_study.py` were reformatted with `ruff
format`, which changes layout only and keeps the parsed code identical by design. I tried to prove that with an AST
comparison, but the check was invalid (Python's string hash is randomised per process). The pre-format copies were
untracked and are gone, so the equivalence rests on ruff's guarantee. Their recorded outputs were not re-run or
modified.

## 7. Temporal validation (Phase 8)

Not run. `docs/TEMPORAL_VALIDATION_PROTOCOL.md` gained §4, recorded in its change log:
- inclusion and exclusion via `target_from_codes`;
- frozen preprocessing and missing-data rules;
- primary and secondary metrics, including the age-band, income and never-smoker outcomes;
- within-year design handling;
- interpretation criteria fixed in advance;
- the untouched list.

§4 requires a research lead's sign-off before any evaluation.

## 8. Unresolved

1. **Causes** of the age-band pattern and the income gap. These cannot be resolved with the same cross-sectional
   rows.
2. **Design-based variance** (Taylor linearisation or replicate weights) is not implemented. Only a PSU bootstrap
   with fixed models exists.
3. **GitHub CI** has never been observed running on GitHub.
4. **Siegel 2024 and the Surgeon General report:** the specific passages still need to be confirmed in the full
   texts (library access).
5. **Uncited bib entries** (3): an editorial choice for the authors.
6. **Version labels:** `package_version` 1.0.0 vs the Compose tag 1.1.0.
7. **Temporal validation** is protocol only.
8. **`docker_smoke.json` in `results/final_v1/verification/`** differs from HEAD (pre-existing re-run). The team
   should decide whether to commit the 2026-12-04 record or restore the 2026-12-03 one.
9. **Exposure beyond localhost** has no rate limiting, accounts or TLS.

## 9. Follow-up verification (2026-12-16)

The handoff was rechecked on the existing branch without changing the model or the saved evaluation. Environment:
Windows, Python 3.13.12 via `uv 0.9.30`, Docker Engine 29.1.5.

| Check | Command | Result |
| --- | --- | --- |
| Lock | `uv lock --check` | Passed; 153 locked packages resolved |
| Lint | `uv run --locked ruff check .` | Passed |
| Format | `uv run --locked ruff format --check .` | Passed; 80 files already formatted |
| Full tests | `uv run --locked pytest -ra` | 140 passed, 1 skipped; the skipped live-container test requires `LCP_API_URL`. One Starlette/httpx deprecation warning. The registry tests were included and passed. |
| Report numbers | `uv run --locked python scripts/verify_report_numbers.py` | 14/14 match; saved CV/test prediction evidence hashes match. This checked saved report values; it did not score a model or repeat the held-out evaluation. |
| Frontend syntax | `node --check web/app.js` | Passed |
| Docker build | `docker build -t lung-cancer-research-api:handoff-verify-20261216 .` | Passed; local image built successfully |
| Container smoke | `uv run --locked python scripts/docker_smoke.py http://127.0.0.1:8001 --out results/handoff_audit/docker_smoke_20261216.json` | 11/11 passed; maximum local/container probability difference `2.08e-17` |
| Live-container pytest | PowerShell: `$env:LCP_API_URL='http://127.0.0.1:8001'; uv run --locked pytest -m docker` | 1 passed |
| Model integrity | SHA-256 of `lr_full`, `lr_reduced`, and `xgb_reduced` artifacts against their manifests | 3/3 matched; `git diff HEAD -- models/final_v1` is empty |
| API shutdown | `docker stop` and `docker rm` on the named verification container | Passed; the verification container and its temporary state volume were removed |

The Docker run used a separate image tag, localhost port 8001, a read-only model bind mount, and an isolated state
volume. Its smoke output is outside the frozen results tree. `git status` showed that
`results/final_v1/verification/docker_smoke.json` was already modified before this follow-up; it was not restored or
changed by these checks. No commit, push, merge, or production/cloud deployment was performed; the container was
started locally for validation only. GitHub CI remains unobserved, and the unresolved research and reference items in
§8 remain open.

## 10. Protected evidence integrity check (2026-12-16)

Read-only verification only. No model was loaded, no held-out rows were parsed or used, and no evaluation was run.
The compressed participant-level prediction files were streamed through gzip solely to calculate their
decompressed-content SHA-256 values.

### Why the earlier PowerShell check exited 1

The attempted loop iterated every property in `evidence_sha256.json`, including its descriptive `note`, and treated
each property name as a path. It therefore tried to hash `...\note`, which does not exist; PowerShell reported a
`Resolve-Path` error and a null-value error. **No evidence file caused that exit code.** Also, the manifest hashes
the *decompressed* contents of the `.gz` files, not their compressed bytes. A raw `Get-FileHash` of a `.gz` file
would not be comparable to the recorded value.

The failing PowerShell logic was:

```powershell
$evidence = Get-Content 'results\final_v1\verification\evidence_sha256.json' -Raw | ConvertFrom-Json
$evidence.PSObject.Properties | ForEach-Object {
    $file = Join-Path (Get-Location) ($_.Name -replace '/', '\')
    $actual = (Get-FileHash $file -Algorithm SHA256).Hash.ToLowerInvariant()
    $match = $actual -eq $_.Value.ToLowerInvariant()
}
```

The exact hash logic in `scripts/verify_report_numbers.py` is `gzip.open(path)` followed by
`hashlib.file_digest(stream, "sha256")`. That script was not run for this check because it parses the saved
predictions to recompute report metrics. Instead, the following PowerShell command used the same content-hash
normalization and did not parse or emit any rows:

```powershell
@'
import gzip, hashlib, json
from pathlib import Path
root = Path.cwd()
manifest = json.loads((root / 'results/final_v1/verification/evidence_sha256.json').read_text())
for rel, expected in manifest.items():
    if rel == 'note':
        continue
    with gzip.open(root / rel, 'rb') as stream:
        actual = hashlib.file_digest(stream, 'sha256').hexdigest()
    print(f'{rel}\n expected_decompressed_sha256={expected}\n actual_decompressed_sha256={actual}\n match={actual == expected}')
'@ | uv run --locked python -
```

### Recorded and actual hashes

| Evidence | Expected SHA-256 | Actual SHA-256 | Result |
| --- | --- | --- | --- |
| Decompressed `results/final_v1/test/test_predictions.csv.gz` | `77a16c70135a50176c38e23c4aede6e08e72fa8a55eb0151cb2cf7232110652f` | `77a16c70135a50176c38e23c4aede6e08e72fa8a55eb0151cb2cf7232110652f` | match |
| Decompressed `results/final_v1/cv/oof_all.csv.gz` | `b5ad78708645c0096c31405f01021a1ac5f922ae549dcf41f0cdb2c169e7ced7` | `b5ad78708645c0096c31405f01021a1ac5f922ae549dcf41f0cdb2c169e7ced7` | match |
| `models/final_v1/lr_full.skops` (manifest) | `53a18c0096f78ef1790eb29683c9822e07a017d462189ec958e69bc0fff61a74` | `53a18c0096f78ef1790eb29683c9822e07a017d462189ec958e69bc0fff61a74` | match |
| `models/final_v1/lr_reduced.skops` (manifest) | `8aa1ec783746bd99ad32f09a608a6bea6ac0e6e2ee880456737c5950f61a2cfe` | `8aa1ec783746bd99ad32f09a608a6bea6ac0e6e2ee880456737c5950f61a2cfe` | match |
| `models/final_v1/xgb_reduced.skops` (manifest) | `89c0931f5ff0459640b1a31e7e50874ec08babc516fbacb99de7d6ea4f29f205` | `89c0931f5ff0459640b1a31e7e50874ec08babc516fbacb99de7d6ea4f29f205` | match |

The primary manifest `models/final_v1/lr_reduced.json` has SHA-256
`fa52edb1366b73b8054fc2717d1c0a8d9843242952d60547ace7f78adf1ac851`, matching its registry source hash. Its frozen
model version is `lr_reduced@final_v1+8aa1ec783746`; `recall_0.60` is `0.009752910401242721`, equal to the registry
value. The registry source hashes also match the actual files for:

| Evaluation artifact | Expected and actual SHA-256 |
| --- | --- |
| `results/final_v1/cv/operating_summary.csv` | `74e3a3f6f80835ac496922b0dfe0fa422851f380bb51f06f02aa09f129f9a1be` |
| `results/final_v1/cv/summary.csv` | `ceeeeea54fe77775ca871f4e962f05db78f7dd7866e2e90207b4d02b634a5cc1` |
| `results/final_v1/test/test_metrics.csv` | `79314787c962dcb313c5fd3e3ec26ac524100cb5216d58a54a6ef095fb973cda` |
| `results/final_v1/test/test_operating_points.csv` | `47a5f7e533fc684230099080a39d18cb5ac99e85dba508a1e17fc81750c459d3` |
| `results/final_v1/test/test_run.json` | `a3028595f969b174924549b2fb831744d59d1afa225e794aebc67ba948f22dba` |

### Pre-existing Docker smoke record

`results/final_v1/verification/docker_smoke.json` is not listed in `evidence_sha256.json`. Its SHA-256 differs from
the Git `HEAD` version:

| File | Expected SHA-256 (Git `HEAD`) | Actual SHA-256 (worktree) |
| --- | --- | --- |
| `results/final_v1/verification/docker_smoke.json` | `f3cd2baa9cd2e2fc45595bb163fefa610c2b19bb35c90f79532e3cde4fd84572` | `fed9eb2149fc1635b9dcc4ff079725fcfbb3db5bb0d8f3fa9e7c4f09c097f438` |

`git diff -- results/final_v1/verification/docker_smoke.json` shows only the smoke record's environment/run metadata:
`image_id`, Compose container details, log timestamps, and `checked_utc`. Its check results remain 11/11 passed,
with the same model version and artifact hash. The modification was present at the initial worktree inspection and
is a legitimate pre-existing rerun record, not a held-out evaluation artifact. It was not changed in this
verification.

The Docker smoke run in §9 wrote to `results/handoff_audit/docker_smoke_20261216.json` via explicit `--out`; it did
not overwrite the protected file or any model/test evidence. After that run, the prediction, OOF, and aggregate
evaluation hashes above still matched their recorded values.

### Integrity conclusion and scope

**PASS:** every model artifact hash in its manifest, the frozen primary manifest/threshold, both participant-level
prediction evidence hashes, and the registered CV/test aggregate evaluation hashes checked here match. The
pre-existing Docker smoke JSON differs from Git `HEAD` for the metadata reasons above; it has no recorded evidence
manifest hash and is not evaluation evidence. No repair or overwrite was made.

This is not a claim that every auxiliary/generated file under `results/final_v1/` has a separate SHA-256 record.
Other tracked files under that tree are unchanged from `HEAD` according to
`git diff --name-status HEAD -- results/final_v1`. This check establishes byte integrity for the listed files; it
does not validate their scientific meaning, inspect prediction rows, or repeat held-out evaluation.
