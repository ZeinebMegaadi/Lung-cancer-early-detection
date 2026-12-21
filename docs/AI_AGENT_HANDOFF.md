# AI agent handoff

This is the authoritative operational handoff for future developers and coding agents. Read it before changing code.
It describes the current worktree, not a clean clone. Verify the current branch and status before every task.

## 1. Project overview

This research repository studies how well NHIS 2019–2023 survey answers identify adults who report a lifetime
lung-cancer history. It is not a diagnosis, screening, early-detection, future-incidence, or clinical-risk product.

The Python research pipeline builds and evaluates a frozen model; a FastAPI service loads the model and serves both a
JSON API and a plain HTML/CSS/JavaScript website. The website includes research results, single prediction, reviewed
document extraction, batch validation/scoring, data contribution, and admin lifecycle pages. Docker packages the
service and website. The approved model is `lr_reduced@final_v1+8aa1ec783746`.

The next phase should focus on a small, testable frontend integration step. The bundled website already calls the API
and is served from the same origin. Do not assume a separate frontend exists: first decide whether the next frontend
will replace/extend `web/` or be hosted separately. The backend and research pipeline are not a greenfield
implementation target.

## 2. Repository map

| Path | Responsibility |
| --- | --- |
| `api/main.py` | FastAPI application, validation and error handlers, CORS, routes, model selection, and static website mount. |
| `web/index.html`, `web/app.js`, `web/style.css`, `web/fx.js`, `web/lung.js`, `web/vendor/` | Bundled website. Plain JavaScript; no frontend package manager, build step, or separate dev server is configured. Third-party files (three.js, GSAP, pixelarticons, fonts) are vendored in `web/vendor/` with versions and licenses in `web/vendor/README.md`. `lung.js` draws a decorative, procedural 3D lung on the dashboard (no data); `fx.js` holds optional visual effects. `web/slides/` is a presentation deck for the project video (served at `/slides/`, reuses the site's theme and effects; static numbers from the model card); its timed narration and demo steps are in `docs/VIDEO_SCRIPT.md`. |
| `src/lung_cancer_pipeline/config.py` | Cohort, features, constants, paths, and research framing. Changes can alter methodology. |
| `src/lung_cancer_pipeline/data.py` | NHIS cohort creation, target and survey fields, split, and test-data guard. |
| `src/lung_cancer_pipeline/model.py`, `cv.py`, `final.py`, `metrics.py`, `figures.py` | Shared model pipeline, CV, one-time final evaluation, metrics, and figures. |
| `src/lung_cancer_pipeline/artifacts.py`, `predict.py` | Model artifact verification/loading and the single inference function. |
| `src/lung_cancer_pipeline/uploads.py` | In-memory file checks, PDF/DOCX/TXT extraction, and CSV/XLSX validation. |
| `src/lung_cancer_pipeline/registry.py` | Local contribution, snapshot, candidate-training, and model-registry state under `LCP_STATE_DIR`. |
| `models/final_v1/` | Frozen model artifacts and JSON manifests. Do not write here. |
| `results/final_v1/` | Frozen CV, final-fit, held-out test, figures, and verification evidence. Do not write here. |
| `results/registry/` | Derived research-results registry and experiment table; source hashes are tested. |
| `results/rare_event_v1/`, `results/experimental_v2/`–`experimental_v4/`, `results/subgroup_uncertainty_v1/` | Historical/post-freeze analyses; not new approved models. |
| `scripts/` | Research runs, registry/report builders, verification, download, and Docker smoke utilities. Inspect output paths before running. |
| `tests/` | Pytest unit, API, synthetic end-to-end, platform, registry, and data tests. |
| `docs/report/` | LaTeX research report, generated tables, figures, and archived editions. `project_research_report.pdf` is the final edition submitted on 2026-12-21. The team compiled it on Overleaf from the 2026-12-20 source revision, which added §9 website screenshots. Wording edits made on Overleaf (for example "the final model" for `final_v1`) are not in the repo source, so the PDF is authoritative; see `docs/FINAL_REPORT_CHANGELOG.md`. |
| `data/` | Raw, cleaned, and derived data. Do not add participant-level or restricted data. |
| `.github/workflows/ci.yml` | Defined CI workflow. It was untracked in the inspected worktree and no GitHub run was visible. |
| `Dockerfile`, `docker-compose.yml`, `.dockerignore` | Container build, local-only port binding, read-only model mount, and state volume. |
| `pyproject.toml`, `uv.lock`, `requirements*.txt` | Python 3.13 environment and locked/exported dependencies. Do not change dependencies in this documentation task. |

Two registries have different jobs: `results/registry/verified_results.json` records research values and source
hashes; `src/lung_cancer_pipeline/registry.py` manages local contributions and candidate-model lifecycle state.

## 3. Verified current state

Statuses below distinguish implementation from verification. Test results are from this documentation task unless
otherwise identified; they do not imply a new research evaluation.

| Component | Current status | Evidence | Remaining work |
| --- | --- | --- | --- |
| Research pipeline | Implemented; current pytest suite passes. Historical analysis outputs are present. No model selection or held-out evaluation was run for this handoff. | `src/lung_cancer_pipeline/`; `scripts/`; `results/`; 140 passed in `uv run --locked pytest -ra`. | Research limitations are listed in §8; no pipeline change is authorized by this handoff. |
| Approved model | Frozen; three artifact SHA-256 values matched their manifests in a read-only check. `final_v1` files were not edited here. | `models/final_v1/*.json`; primary model `8aa1ec783746bd99ad32f09a608a6bea6ac0e6e2ee880456737c5950f61a2cfe`. | Preserve files, features, preprocessing, hyperparameters, and threshold. |
| Model registry | Candidate lifecycle is implemented; registry/platform behavior is covered by synthetic tests. It is a local governance demonstration, not model validation for NHIS adults. | `src/lung_cancer_pipeline/registry.py`; `tests/test_platform.py`; `docs/PLATFORM_GUIDE.md`. | Keep candidates separate; no claim that a candidate improves on `final_v1`. |
| API | Implemented; live startup, `/health`, `/api/schema`, and `/` returned successfully during this task. Contract and error cases are covered by tests. | `api/main.py`; `tests/test_api.py`; `tests/test_api_handoff.py`; `docs/API_REFERENCE.md`. | No confirmed contract break for the bundled same-origin website. |
| Frontend | Implemented as an eight-section static site and integrated with relative same-origin API calls. API tests pass; no browser automation suite is configured. | `web/index.html`; `web/app.js`; `web/style.css`; HTTP check returned 200; prior walkthrough evidence is in `docs/FINAL_HANDOFF_AUDIT.md`. | Decide same-origin vs separately hosted frontend; add browser-level regression coverage if required. |
| Document prediction | Extraction and reviewed-form workflow implemented; extraction itself never scores. API tests cover extraction statuses and the no-score endpoint behavior. | `src/lung_cancer_pipeline/uploads.py`; `web/app.js`; `tests/test_platform.py`. | Browser workflow is not covered by automated end-to-end tests. |
| Batch prediction | CSV/XLSX validation and scoring implemented; invalid rows are reported and excluded. | `api/main.py`; `src/lung_cancer_pipeline/uploads.py`; `tests/test_platform.py`. | Browser workflow is not covered by automated end-to-end tests. |
| Contribution workflow | Implemented; public submission stores suitable, de-identified labelled data as pending. Synthetic tests cover validation and lifecycle behavior. | `api/main.py`; `src/lung_cancer_pipeline/registry.py`; `tests/test_platform.py`. | Do not upload real patient records; contribution does not imply scientific suitability. |
| Admin functionality | Implemented behind a bearer token; disabled unless `LCP_ADMIN_TOKEN` is at least 16 characters. | `api/main.py`; `web/app.js`; `tests/test_api_handoff.py`; `tests/test_platform.py`. | No user accounts or production identity integration; keep admin private. |
| Authentication/security | Partial/local-demo controls only: upload validation, generic errors, no input-value logging, explicit CORS allow-list, admin bearer token. No TLS, account system, or API rate limiting. | `api/main.py`; `docs/PLATFORM_GUIDE.md` §8; `docs/DOCKER_DEPLOYMENT.md`. | Do not expose beyond localhost without a separately approved security/deployment design. |
| Tests | 140 passed, 1 skipped; the skipped test needs `LCP_API_URL`. One Starlette/httpx deprecation warning was emitted. Ruff lint/format and `node --check web\\app.js` passed. | Commands/results in §6; `tests/`. | The browser workflows lack automated E2E coverage; live-container pytest was not run in this task. |
| Docker | Configuration parses with `docker compose config --quiet`. Prior local build/smoke results (11/11) are recorded in the handoff audit; no image build was run in this task. | `Dockerfile`; `docker-compose.yml`; `docs/DOCKER_DEPLOYMENT.md`; `docs/FINAL_HANDOFF_AUDIT.md` §9. | Re-run build/smoke only when needed and direct new output away from `results/final_v1/`. |
| CI | Workflow definition exists in the worktree, but `.github/` was untracked at inspection. `gh workflow list` and `gh run list` returned no entries. | `.github/workflows/ci.yml`; `docs/DEVELOPMENT.md`. | Remote CI status is unverified; workflow must be available to GitHub before a run can be observed. |
| Documentation | Detailed API, platform, reproducibility, deployment, scientific, and audit references exist. This file is now the sole authoritative developer/AI handoff. | `docs/` and linked references in §9. | Keep one handoff; update the specific reference document when its subject changes. |

## 4. Remaining engineering tasks

The bundled same-origin application has no confirmed API/frontend contract mismatch. Task `P0-FE-01` is conditional:
it blocks a separately hosted frontend, not the current website. Do not implement that architecture until the hosting
decision is made.

### P0 — Required before a separate frontend integration is complete

#### P0-FE-01 — Decide and implement the frontend origin contract

- **Priority / exact problem:** P0, conditional. `web/app.js` uses relative paths such as `/api/schema`; there is no
  configurable API base URL. `api/main.py` supports `LCP_CORS_ORIGINS`, but `docker-compose.yml` does not pass that
  variable through.
- **Why it matters:** A frontend hosted on a different origin cannot use the current relative calls, and Docker
  Compose does not currently configure the API's CORS allow-list.
- **Relevant paths:** `web/app.js`, `api/main.py`, `docker-compose.yml`, `docs/API_REFERENCE.md`.
- **Expected implementation:** First decide whether to use a same-origin reverse-proxy/dev-server proxy or a
  separately hosted frontend. For the latter, add an explicit frontend API-base configuration and a narrowly scoped
  CORS setting; never use wildcard origins.
- **Acceptance criteria:** Decision is recorded; deployed frontend obtains `/api/schema` and can submit a valid
  synthetic `/api/predict` request from its intended origin; a disallowed origin is rejected; admin headers work only
  when the admin feature is intentionally enabled.
- **How to test:** Run the frontend and API on distinct local origins; verify browser preflight and prediction for
  the allowed origin, plus a blocked request from a non-allowed origin. If same-origin is selected, test the proxy
  routing instead.
- **Dependencies / blockers:** Hosting target and origin are not specified.
- **Status:** `NEEDS DECISION`; no code change is justified until the hosting approach is chosen.

### P1 — Required before a complete engineering handoff

#### P1-UI-01 — Add browser-level regression tests for the shipped workflows

- **Priority / exact problem:** P1. Current tests validate API behavior but do not automate the rendered website or
  browser interaction states.
- **Why it matters:** API tests cannot catch broken navigation, form generation, document-review gating, file-upload
  interactions, or UI handling of API errors.
- **Relevant paths:** `web/index.html`, `web/app.js`, `tests/`, `.github/workflows/ci.yml`, `pyproject.toml`.
- **Expected implementation:** Add a minimal browser test harness using synthetic fixtures only. Cover a single
  prediction, document extraction remaining unscored until review/confirmation, batch validation plus the no-usable-
  rows error, and contribution/admin authorization states.
- **Acceptance criteria:** Tests run repeatably against a local test server; cover loading, success, and failure
  feedback; do not use or save participant-level data; run in CI or clearly document why CI cannot run them.
- **How to test:** Run the focused browser suite locally, then the full pytest suite and the CI job that includes it.
- **Dependencies / blockers:** Choose a browser test tool compatible with the project's Windows/Linux environments;
  no frontend test package is currently configured.
- **Status:** Not implemented; existing API tests and the prior manual walkthrough are not browser automation.

#### P1-CI-01 — Observe a successful GitHub Actions run

- **Priority / exact problem:** P1. The workflow file exists only as untracked worktree content and no workflow or run
  appeared in the GitHub CLI queries during this task.
- **Why it matters:** Local test results do not prove GitHub's runner, workflow permissions, dependency scans, and
  Docker job all work remotely.
- **Relevant paths:** `.github/workflows/ci.yml`, `docs/DEVELOPMENT.md`.
- **Expected implementation:** Once the owner authorizes the workflow to be published, make it available on the
  intended branch and address any failing CI steps. This handoff does not authorize committing or pushing.
- **Acceptance criteria:** A GitHub Actions run for the intended branch completes all test, Docker, and security jobs
  successfully, with the run URL recorded in the project handoff/audit.
- **How to test:** `gh workflow list --repo ZeinebMegaadi/Lung-cancer-early-detection`; then
  `gh run list --repo ZeinebMegaadi/Lung-cancer-early-detection --branch <branch>`.
- **Dependencies / blockers:** Owner authorization to publish/push; workflow is currently untracked.
- **Status (2026-12-20, resolved):** The workflow is now on GitHub. Runs for 8dff49d, c2fc6bd and 4dea8e8 passed the Docker job
  but failed two others:
  - **Secret scan:** a gitleaks false positive, the Docker image tag on `docs/FINAL_HANDOFF_AUDIT.md` line 208 in
    commit 8dff49d. It is now listed in `.gitleaksignore`, and a local `gitleaks git` run reports no leaks.
  - **Tests:** `test_results_registry.py` failed for two reasons:
    - The registry's source hashes were taken from a Windows CRLF checkout, so 31 of the 32 tracked files differ on
      the LF runner. Their content is unchanged.
    - CI rebuilds `cohort.csv.gz`, and the gzip header holds the build time, so `cohort.sha256` can never be
      reproduced.
  - **Fix:** the hash check now ignores line endings (`same_content` in `scripts/build_results_registry.py`). A
    rebuilt git-ignored cohort summary is checked value by value, except for that one gzip hash.
  - **Not changed:** the registry file, `final_v1` and all results.
  - **Local check, with the cohort rebuilt from the committed raw files:** 131 passed, 5 skipped. Five failed only
    because the local venv lacks the pinned `pypdf` and `openpyxl`, which CI installs.
  - **Resolved:** run 50678016023 for ee4a45f on `feature/frontend-redesign` passed all three jobs (lint and
    tests, Docker build and smoke test, dependency and secret scans):
    https://github.com/ZeinebMegaadi/Lung-cancer-early-detection/actions/runs/50678016023. On 2026-12-21 the branch
    was fast-forwarded into `main`; that push starts CI on `main`, whose result is on GitHub Actions.

#### P1-SEC-01 — Approve a security design before any non-local deployment

- **Priority / exact problem:** P1 only if the service will be exposed outside localhost. It has no TLS, user accounts,
  or request-rate limiting; the admin API uses a shared bearer token.
- **Why it matters:** The current controls are appropriate only for a local research demonstration, not a public
  health-data service.
- **Relevant paths:** `api/main.py`, `web/app.js`, `docker-compose.yml`, `docs/DOCKER_DEPLOYMENT.md`,
  `docs/PLATFORM_GUIDE.md`.
- **Expected implementation:** Before exposure, select and configure an authenticating TLS reverse proxy, request
  and rate limits, admin-route isolation, secret management, and an approved data-handling/retention policy. Do not
  collect real health data under the current demo setup.
- **Acceptance criteria:** External requests use TLS; rate and body limits are enforced at the edge; admin routes are
  unreachable to unauthenticated/public users; secrets are not committed; security tests and deployment checks pass.
- **How to test:** Deployment-specific security checks, including TLS, request limits, origin allow-list, and
  unauthorized admin calls. The current localhost-only Compose binding is not evidence of production readiness.
- **Dependencies / blockers:** No external hosting target, identity provider, or production data-governance decision.
- **Status:** `NEEDS DECISION`; no external deployment is authorized or documented as ready.

### P2 — Future improvements

#### P2-UI-01 — Reject oversized files before upload

- **Priority / exact problem:** P2. The browser `accept` attributes filter file-picker suggestions, but the website
  does not check the 5 MB limit before sending; the API enforces the limit and returns an error.
- **Why it matters:** Early feedback avoids unnecessary transfer and makes upload failure clearer.
- **Relevant paths:** `web/index.html`, `web/app.js`, `src/lung_cancer_pipeline/uploads.py`.
- **Expected implementation:** Add a shared client-side size check for document, batch, and contribution uploads,
  while retaining server-side validation as authoritative.
- **Acceptance criteria:** Files above the limit are not sent and receive an accessible inline error; files at or
  below the limit still reach server validation; server enforcement remains unchanged.
- **How to test:** Browser tests for files just below and above 5 MB and existing API upload-limit tests.
- **Dependencies / blockers:** None.
- **Status:** Not implemented; server-side limit is implemented and tested.

#### P2-OPS-01 — Resolve the displayed package/image version convention

- **Priority / exact problem:** The manifest/API reports package version `1.0.0`; Compose tags its image `1.1.0`.
- **Why it matters:** The values can confuse release identification and support diagnostics.
- **Relevant paths:** `pyproject.toml`, `docker-compose.yml`, `api/main.py`, `docs/API_REFERENCE.md`.
- **Expected implementation:** Decide whether these are independent package/platform versions; if not, align the
  displayed values and document the versioning rule.
- **Acceptance criteria:** `/health`, package metadata, and the published container tag have an explicitly documented,
  consistent interpretation; tests assert the chosen convention.
- **How to test:** Check `/health`, package metadata, Compose image tag, and version-related tests.
- **Dependencies / blockers:** Owner/release decision on versioning.
- **Status:** Open; decision required before changing a label.

## 5. Frontend/API integration contract

### Origin, base URL, and endpoints

- **Bundled site:** FastAPI serves `web/` at `/`. The page uses relative URLs, so the intended default is one origin:
  `http://127.0.0.1:8000` locally or the Compose-published localhost origin.
- **Standalone development frontend:** Use a development-server proxy for `/api`, `/predict`, and `/health`, or
  resolve `P0-FE-01` and configure `LCP_CORS_ORIGINS` with exact origins. CORS is off by default. The API allows
  `GET`/`POST` and `Authorization`/`Content-Type` when origins are explicitly set. Compose does not currently forward
  `LCP_CORS_ORIGINS`.
- **Complete schemas and status codes:** See [`API_REFERENCE.md`](API_REFERENCE.md) and live `/docs` or
  `/openapi.json`; do not copy the full API schema into frontend code or this handoff.

| Workflow | Endpoint(s) | Integration requirements |
| --- | --- | --- |
| Liveness / model identity | `GET /health` | Check `status`, model version and threshold. |
| Form schema | `GET /api/schema` | Generate fields/categories/help from this endpoint; do not duplicate allowed category values. |
| Single prediction | `POST /api/predict` (explanation) or `POST /predict` | Send all 11 fields, strict JSON types, exact categories; render research limitations beside score. |
| Document extraction | `POST /api/documents/extract` | `multipart/form-data`, one `file`; returns suggested fields and statuses, never a score. User must review/complete values before calling `/api/predict`. |
| Batch validation | `POST /api/datasets/validate` | CSV/XLSX `file`; returns report and first 10 usable records; no score. |
| Batch prediction | `POST /api/predict/batch` | CSV/XLSX `file`; display summary, ignored columns and excluded rows; row number is file line number, header = 1. |
| Project/results pages | `GET /api/project`, `/api/results`, `/api/model/info`, `/api/model/metrics` | Show provenance and limitations with values. Results registry may be unavailable in deployments where its file is absent. |
| Figures/docs/dictionary | `GET /api/figures/{name}`, `/api/docs/{name}`, `/api/data-dictionary` | Names are allow-listed; unknown names return 404. |
| Contribution | `POST /api/contributions` | Public write; requires `file`, `source`, `note`, `deidentified=true`; suitable submissions are stored pending and do not train. |
| Administration | `/api/contributions*`, `/api/datasets/{id}/validation`, `/api/training/jobs*`, `/api/experiments`, `/api/models/{version}*` | Bearer token in `Authorization`; disabled with 503 unless configured. Never expose admin controls publicly. |
| Model registry | `GET /api/models`, `/api/models/{version}` | Public read; never allow a client-supplied filesystem model path. |

Admin lifecycle sequence: list/review pending contributions; approve one to create an immutable snapshot or reject it;
start a candidate training job for an approved contribution; poll job status; inspect the candidate; approve and
deploy it as separate actions, or roll back to the baseline. This is a governance demonstration, not evidence that a
candidate is better for NHIS adults. The UI requires a second click before approve/reject/deploy.

### Requests, uploads, errors, and UI states

- Read the field names, exact allowed categories, age range and unknown-value rules from `GET /api/schema`.
  `age` is a number or `null`; every categorical field is required and uses an exact schema category. For missing
  values use `"Unknown"` where allowed; `race_ethnicity` and `income_group` have no `"Unknown"` option.
- Uploads are one file per request, max 5 MB and require `Content-Length`. Batch files are CSV or XLSX, up to 50,000
  rows. Document files are text-layer PDF (20 pages maximum), DOCX or TXT; there is no OCR. ZIP expansion is capped
  at 50 MB. Parsing is in memory; accepted contributions are the intentional exception and persist under
  `LCP_STATE_DIR`.
- Errors are JSON with `detail`; validation may include `errors: [{field, problem}]`, and dataset errors may include
  `report`. Relevant statuses include 400 (file), 401 (bad/missing admin token), 404, 409, 411 (missing
  `Content-Length`), 413 (request limit), 422 (invalid input/no usable rows/unsuitable contribution), 429
  (contribution queue), 500 (generic internal error), and 503 (admin disabled).
- Show an in-progress state for uploads/scoring, a success state with result/provenance, and an accessible inline
  error state. Do not silently drop invalid rows; display the API report. Never log, persist in browser storage, or
  send answers/scores to analytics.
- For predictions, always show the research-only disclaimer and limitations. A low score does not rule out a
  history; the model is not a diagnosis, screening, early-detection, incidence, or future-risk tool. A ratio to
  training prevalence is not a relative risk.
- Document fields are suggestions. `inferred` values need confirmation; `ambiguous`, `invalid`, and `missing` require
  user input. Do not enable scoring until all required values have been reviewed.
- Admin's browser token is held in `sessionStorage` by the current website. This is not a user-account or production
  authentication system.

## 6. Development and verification commands

Run commands from the repository root. The current environment requires Python `>=3.13,<3.14`.

| Purpose | Command | Verification |
| --- | --- | --- |
| Install locked environment | `uv sync --locked --all-extras` | Documented project setup; not run during this documentation task. |
| Tests | `uv run --locked pytest -ra` | Run this task: 140 passed, 1 skipped (live-container test requires `LCP_API_URL`), 1 deprecation warning. |
| API + website | `uv run --locked uvicorn api.main:app --host 127.0.0.1 --port 8000` | Same command started successfully on port 8766 with an isolated temporary `LCP_STATE_DIR`; `/health`, `/api/schema`, and `/` responded. |
| Frontend | No standalone start/build command; start the API and open `http://127.0.0.1:8000/`. | Static website served by FastAPI; `node --check web\app.js` passed. |
| Lint | `uv run --locked ruff check .` | Passed during this task. |
| Formatting | `uv run --locked ruff format --check .` | Passed; 80 files already formatted. |
| Docker Compose syntax | `docker compose config --quiet` | Passed during this task. |
| Docker run | `docker compose up -d --build`; stop with `docker compose down` | Not run during this task. Prior local 11/11 smoke evidence is in [`FINAL_HANDOFF_AUDIT.md`](FINAL_HANDOFF_AUDIT.md). |
| CI-equivalent dependency export | `uv export --frozen --no-dev --no-emit-project -o requirements-api.txt -q` and `uv export --frozen --all-extras --no-emit-project -o requirements.txt -q` then `git diff --exit-code requirements-api.txt requirements.txt` | Defined in CI; not run here because it writes the currently dirty requirement files. |
| CI dependency scan | `uvx pip-audit==2.10.1 -r requirements.txt --require-hashes --disable-pip --progress-spinner off` | Defined in CI; not run during this task. |
| CI secret scan | `docker run --rm --user "$(id -u):$(id -g)" -v "$PWD:/repo" ghcr.io/gitleaks/gitleaks:v8.30.1@sha256:c00b6bd0aeb3071cbcb79009cb16a60dd9e0a7c60e2be9ab65d25e6bc8abbb7f git /repo --redact --no-banner` | Defined in CI; Linux command, not run on this Windows task. |

CI is defined by [`.github/workflows/ci.yml`](../.github/workflows/ci.yml). Do not run data/model/report builders as
part of routine frontend work. In particular, do not run `evaluate-test`, and inspect output destinations before
running any smoke or registry/report script.

## 7. Critical constraints

### Research and model

- `final_v1` is the approved, frozen model. Never refit, overwrite, or silently replace it.
- Do not change its threshold, input features, preprocessing, or hyperparameters without explicit research approval.
- Never use held-out test data for model selection, tuning, or threshold choice. Do not rerun held-out evaluation.
- Preserve model manifests, hashes, CV/test evidence, and report provenance. Keep experiments in separate outputs and
  never promote candidates by implication.
- The target is self-reported **lifetime lung-cancer history**, not incidence, early detection, diagnosis, screening,
  or future risk. This repository is research software, not a clinically validated medical product.

### Repository and working rules

- The inspected branch is `feature/ml-engineering-completion`; the worktree already contains extensive modified and
  untracked work. Never discard it, reset, clean, stash, or overwrite it.
- Do not commit, push, merge, or deploy without explicit authorization.
- Do not add participant-level data or raw restricted datasets. The currently untracked files in `data/raw/nhis/`
  must not be staged as part of this handoff.
- Preserve scientific traceability. Do not edit protected model/evaluation artifacts to make documentation checks
  pass.
- Inspect before editing; make focused changes; run relevant tests; report only checks actually performed; do not
  silently change behavior.
- Do not add AI-generated co-author or attribution lines to commits.

## 8. Known limitations and external dependencies

### Research limitations — not ordinary frontend implementation tasks

- **Temporal validation:** NHIS 2024–2025 has a written protocol but has not been evaluated. The protocol requires
  research-lead sign-off and checks for question/routing changes, re-interviews/linkage, and survey design before the
  one-time evaluation. See [`TEMPORAL_VALIDATION_PROTOCOL.md`](TEMPORAL_VALIDATION_PROTOCOL.md).
- **Survey variance:** full design-based variance estimation (e.g. Taylor linearization or replicate-weight/Rao–Wu
  methods) is not implemented. Weighted metrics are sensitivity analyses; the existing PSU bootstrap is not a full
  design-based validation. See [`STATISTICAL_LIMITATIONS_AND_SURVEY_DESIGN.md`](STATISTICAL_LIMITATIONS_AND_SURVEY_DESIGN.md).
- **Subgroups:** age-band calibration remains miscalibrated (notably under 50); income-group recall differs. Causes
  are unresolved and cannot be established from the same cross-sectional rows. Small race/ethnicity groups do not
  support conclusions. Do not turn these findings into a model change without new data and approval.
- **External/clinical validity:** there is no external, temporal, prospective, clinical, or regulatory validation.
- **References:** the bibliography audit reports three uncited entries (`cawley2010`, `collins2015`, `varma2006`)
  and requests full-text confirmation of two claims attributed to Siegel 2024 and the Surgeon General report. See
  [`REFERENCE_VERIFICATION_AUDIT.md`](REFERENCE_VERIFICATION_AUDIT.md).

### Engineering and operations

- GitHub CI passed on `feature/frontend-redesign` (run 50678016023, commit ee4a45f; see P1-CI-01). On 2026-12-21 the
  branch was fast-forwarded into `main`; the CI run on `main` is on GitHub Actions.
- No production identity/accounts, TLS, or API rate limiting are provided. Docker binds to localhost by default.
- `pyproject.toml` package version `1.0.0` and the Compose image tag `1.1.0` differ; decide whether this is an
  intentional package/platform version distinction before changing either.
- Browser E2E automation is absent; the API and backend workflows have pytest coverage, and a prior manual browser
  walkthrough is recorded in the audit.

## 9. Documentation map and disposition

This handoff replaces the overlapping developer/frontend/reproducibility *handoff* instructions. The API reference
and distinct research, platform, reproducibility, deployment, and presentation documents remain the source of their
specialist detail.

| Document | Disposition |
| --- | --- |
| `README.md` | Short project entry point to this handoff and the specialist references. Since 2026-12-21 it also shows website screenshots, reusing `docs/report/figures/web_*`. |
| `docs/AI_AGENT_HANDOFF.md` | This single authoritative developer/AI handoff. |
| `docs/API_REFERENCE.md` | Retained: full route, schema, error, and configuration reference; do not duplicate it here. |
| `docs/FRONTEND_HANDOFF.md` | Merged into §§4–6 and removed; its full API schemas remain in `API_REFERENCE.md`. |
| `docs/DEVELOPER_HANDOFF.md` | Merged into §§2–8 and removed. |
| `docs/REPRODUCIBILITY_GUIDE.md` | Setup/verification summary merged into §6; removed. Research/data reproducibility detail remains in `REPRODUCIBILITY.md`. |
| `docs/PLATFORM_GUIDE.md` | Retained: end-user website, upload, lifecycle, and privacy reference; not the developer handoff. |
| `docs/REPRODUCIBILITY.md`, `docs/DEVELOPMENT.md`, `docs/DOCKER_DEPLOYMENT.md` | Retained for distinct reproducibility, CI/test, and Docker detail. |
| `docs/DEMO_GUIDE.md` | Retained as a presentation script, not a developer next-steps document. |
| `docs/model_card.md`, `docs/methodology.md`, `docs/RARE_EVENT_REPORT.md`, `docs/STATISTICAL_LIMITATIONS_AND_SURVEY_DESIGN.md`, `docs/TEMPORAL_VALIDATION_PROTOCOL.md`, `docs/REPORTING_CHECKLIST.md` | Retained as distinct scientific/model reference material. |
| `docs/FINAL_HANDOFF_AUDIT.md`, `docs/FINAL_ENGINEERING_REPORT.md`, `docs/FINAL_IMPLEMENTATION_AUDIT.md`, `docs/FINAL_RESEARCH_QUALITY_AUDIT.md`, `docs/FINAL_REPORT_AUDIT.md`, `docs/FINAL_REPORT_CHANGELOG.md`, `docs/FINAL_AUDIT.md`, `docs/FINAL_PRESENTATION_READINESS_AUDIT.md`, `docs/PRE_SUBMISSION_AUDIT.md`, `docs/REFERENCE_VERIFICATION_AUDIT.md`, `docs/INDEPENDENT_REVIEW.md`, `docs/AUDIT_PHASE_A.md`, `docs/PHASE_B_PLAN.md`, `docs/ENGINEERING_COMPLETION_PLAN.md`, `docs/midterm-feedback-changelog.md` | Retained as dated research, audit, or historical evidence; older claims must be interpreted using later dated corrections, not treated as current instructions. |
| `docs/report/`, `docs/report/archive/*/README.md`, `results/`, `data/README.md`, `results/**/README.md`, `report/README.md`, `legacy/README.md`, `CHANGES_PLAN.md` | Retained; research traceability, project/data context, and historical material. |

## 10. First instruction for the next AI agent

1. Read this handoff.
2. Inspect the current branch and working tree; preserve every existing change.
3. Inspect the frontend and its API contract in `web/`, `api/main.py`, and `docs/API_REFERENCE.md`.
4. Identify whether the next frontend is same-origin or separately hosted. If not specified, resolve `P0-FE-01` as a
   decision before implementation.
5. Propose a small plan for the highest-priority incomplete integration task and wait for approval before broad
   architectural changes.
