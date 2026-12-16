# API reference

The contract of the FastAPI service in `api/main.py` (package version 1.0.0, model `lr_reduced@final_v1+8aa1ec783746`).
Every example below was produced by the running code on 2026-12-15, then shortened where marked `…`. The interactive
OpenAPI page is at `/docs`, and the machine-readable spec is at `/openapi.json` (24 paths, grouped by tag).

> The service estimates whether an adult with given survey answers **reports a lifetime lung-cancer history** in
> the NHIS 2019–2023 sample. It is a research model. It is not a diagnosis, screening, early-detection or future-risk
> tool, and it has no clinical validation.

## 1. Conventions

| Topic | Rule |
| --- | --- |
| Base URL | `http://127.0.0.1:8000` locally and in Docker. Paths below are relative. |
| Format | JSON in and out, except file uploads (`multipart/form-data`), figures (`image/png`) and documents (`text/markdown`). |
| Authentication | None for public routes. Admin routes need `Authorization: Bearer <LCP_ADMIN_TOKEN>` and are **disabled (503)** unless the server has a token of at least 16 characters. |
| State | Only `POST /api/contributions` and the admin routes change server state, in `LCP_STATE_DIR` (default `var/platform/`, a volume in Docker). Prediction routes are stateless and write nothing. |
| Errors | Always a JSON object with `detail` (a string). Validation errors add `errors: [{field, problem}]`; dataset errors add `report`. No stack traces, file paths or submitted values are returned. |
| Uploads | One file per request, at most 5 MB, sent with a `Content-Length` header (411 otherwise). Kept in memory, never logged. |
| CORS | Off by default. Set `LCP_CORS_ORIGINS=https://a.example,https://b.example` to allow browser calls from other origins (GET/POST; `Authorization` and `Content-Type` headers). |
| Logging | One JSON line per request (method, path, status, ms) plus event names and counts. No input values. |

### Status codes

| Code | Meaning |
| --- | --- |
| 200 / 202 | success / training job accepted |
| 400 | unreadable or wrong-type upload (`detail` says why: type, empty, not UTF-8, damaged, encrypted PDF, > 20 PDF pages, zip expanding > 50 MB, > 50,000 rows) |
| 401 | admin route, token missing or wrong (when admin is enabled) |
| 404 | unknown figure, document, model version, contribution or job; registry not built |
| 409 | lifecycle conflict (wrong state for the action, artifact failed verification, a job already running) |
| 411 | upload without `Content-Length` |
| 413 | request larger than 5 MB + 64 KB |
| 422 | invalid input (`errors`), batch with no usable rows, or a contribution unsuitable for training (`report`) |
| 429 | too many contributions awaiting review (20) |
| 500 | `{"detail": "internal error"}`; details only in the server log, as the exception type |
| 503 | administration disabled on this server |

## 2. The input record (11 fields, all required)

`GET /api/schema` returns this from the model manifest at runtime. Read it from there rather than hard-coding it.

| Field | Type | Allowed values |
| --- | --- | --- |
| `age` | number or `null` | 18–85 (85 = "85 or older"); `null` = unknown, imputed with the training median 54. A JSON string such as `"62"` or a boolean is rejected. |
| `sex` | string | `Female`, `Male`, `Unknown` |
| `race_ethnicity` | string | `White`, `Hispanic`, `Black`, `Asian`, `AIAN`, `AIAN and other`, `Other or multiple` (no `Unknown`) |
| `education` | string | `Less than high school`, `High school / GED`, `Some college`, `Bachelor`, `Graduate`, `Unknown` |
| `income_group` | string | `Below poverty`, `Low`, `Middle`, `High` (no `Unknown`) |
| `smoking_status` | string | `Never`, `Former`, `Current`, `Unknown` |
| `ever_ecigarette`, `asthma`, `hypertension`, `heart_disease`, `diabetes` | string | `No`, `Yes`, `Unknown` |

Strict validation: exact spelling, no extra fields, no missing fields (send `Unknown` or `null` explicitly). Field
order in the JSON does not matter. The server builds the model's input frame in the manifest's field order.

```json
{"age": 62, "sex": "Female", "race_ethnicity": "White", "education": "Some college", "income_group": "Middle",
 "smoking_status": "Former", "ever_ecigarette": "No", "asthma": "No", "hypertension": "Yes",
 "heart_disease": "No", "diabetes": "No"}
```
(`examples/request.json`; `examples/invalid_request.json` is a rejected one.)

## 3. Endpoints

**Stable** routes are ready for a new frontend. **Admin** routes are a governance demonstration, not a production
workflow.

| Method | Path | Tag | Status | Auth | State | Inference | Purpose |
| --- | --- | --- | --- | --- | --- | --- | --- |
| GET | `/health` | service | stable | – | – | – | liveness + served model identity |
| POST | `/predict` | prediction | stable | – | – | yes | score one record (original endpoint) |
| POST | `/api/predict` | prediction | stable | – | – | yes | score one record + per-field explanation |
| POST | `/api/predict/batch` | prediction | stable | – | – | yes | score a CSV/XLSX file |
| GET | `/api/schema` | prediction | stable | – | – | – | input fields, categories, limits, help text |
| POST | `/api/documents/extract` | documents and datasets | stable | – | – | **no** | suggest field values from a PDF/DOCX/TXT |
| POST | `/api/datasets/validate` | documents and datasets | stable | – | – | – | validation report for a CSV/XLSX |
| GET | `/api/project` | project information | stable | – | – | – | framing, cohort, limitations (incl. post-freeze, from the registry) |
| GET | `/api/results` | project information | stable | – | – | – | results registry (verified values + sources + experiment table) |
| GET | `/api/figures/{name}` | project information | stable | – | – | – | PNG figure (names below) |
| GET | `/api/docs/{name}` | project information | stable | – | – | – | Markdown document (names below) |
| GET | `/api/data-dictionary` | project information | stable | – | – | – | data dictionary rows |
| GET | `/api/model/info` | model information | stable | – | – | – | manifest of the served model (no file paths) |
| GET | `/api/model/metrics` | model information | stable | – | – | – | CV, test, rare-event summaries with provenance |
| GET | `/api/models` | model information | stable | – | – | – | registered models and which is deployed |
| GET | `/api/models/{version}` | model information | stable | – | – | – | one model's registry entry + manifest |
| POST | `/api/contributions` | contributions | experimental | – | **writes** | – | submit a labelled dataset for review (never trains) |
| GET | `/api/contributions`, `/api/contributions/{id}`, `/api/datasets/{id}/validation` | admin | admin | Bearer | – | – | review submissions |
| POST | `/api/contributions/{id}/approve` \| `/reject` | admin | admin | Bearer | **writes** | – | approve (immutable snapshot) or reject (data deleted) |
| POST | `/api/training/jobs` | admin | admin | Bearer | **writes** | trains a *candidate* | train a candidate on one approved snapshot (202) |
| GET | `/api/training/jobs`, `/api/training/jobs/{id}`, `/api/experiments` | admin | admin | Bearer | – | – | job status / succeeded jobs |
| POST | `/api/models/{version}/approve` \| `/deploy` | admin | admin | Bearer | **writes** | – | approve an evaluated candidate; deploy an approved one or roll back to the baseline |

The website (`web/`) is served at `/` as static files.

### 3.1 `POST /predict` and `POST /api/predict`

Body: the input record. Response `200`:

```json
{
  "model_version": "lr_reduced@final_v1+8aa1ec783746",
  "model_name": "lr_reduced",
  "probability": 0.007356680164620414,
  "operating_point": "recall_0.60",
  "threshold": 0.009752910401242721,
  "above_threshold": false,
  "training_prevalence": 0.004114193519472953,
  "ratio_to_training_prevalence": 1.788122053520428,
  "interpretation": "Below the research threshold; this is not a diagnosis or a future-risk estimate.",
  "disclaimer": "Research-model output. … It is not a diagnosis, not a screening result and not a prediction of future cancer; it has no clinical validity and must not be used for medical decisions.",
  "research_only": true,
  "limitations": [
    "Research output only: not a diagnosis, not a screening result and not a clinically validated individual risk.",
    "Estimates whether an adult with these answers REPORTS a lifetime lung-cancer history (cross-sectional survey); it does not predict future cancer.",
    "A score below the threshold does not rule out lung cancer: the model relies almost entirely on age and smoking and flags almost no never-smokers.",
    "Probabilities are on the unweighted NHIS sample scale and are not calibrated within age bands (over-predicted under 50)."
  ]
}
```

- `probability`: the model's estimated probability, on the **unweighted sample scale**, that an adult with these
  answers reports a lifetime lung-cancer history. It is not an individual risk.
- `above_threshold`: `probability >= threshold`. The threshold is frozen. It was chosen on training data to flag about
  60% of training cases, and about 98 of 100 flagged adults are not cases.
- `research_only` is always `true`. `limitations` is a fixed list. The full list is in `GET /api/project`
  (`limitations`, `limitations_post_freeze`).
- `/api/predict` adds `explanation` (`intercept` plus a `contributions` list of `{field, log_odds}`, sorted by size,
  and a `note`) and `missing_handling`. A contribution describes the model's arithmetic, not a cause.

Response `422`:
```json
{"detail": "invalid input", "errors": [{"field": "age", "problem": "Input should be less than or equal to 85"},
                                       {"field": "sex", "problem": "Input should be 'Female', 'Male' or 'Unknown'"}]}
```
Extra field: `{"field": "copd", "problem": "Extra inputs are not permitted"}`. Malformed JSON gives the same shape
with `problem: "JSON decode error"`.

Guarantees, covered by tests:
- Identical input gives an identical output.
- The batch route and the single-record route give the same probability for the same row.
- The container output equals the local pipeline output (difference < 1e-12).
- Every route uses one scoring function (`_score` → `predict.predict` → the artifact's own scikit-learn pipeline).
- Nothing is fitted at inference time.
- No route accepts a model path. Versions are looked up in the server's registry.

### 3.2 `POST /api/predict/batch`

`multipart/form-data`, field `file`: a `.csv` (UTF-8) or `.xlsx` (first sheet), up to 5 MB and 50,000 rows. The
header row must contain the 11 field names. Values are the strings of §2, and an empty `age` cell means unknown.
How other columns are handled:
- **Identifier-like** columns (`id`, `patient`, `name`, `email`, `zip`, …): reported in
  `report.columns.identifier_like_ignored`, never echoed.
- **Outcome-derived** columns (`CANEV_A`, `LUNGCAN_A`, `diagnosis`, …): reported in `outcome_derived_ignored`.
- **`lung_cancer`**: reported as `target_present`. It is never used for scoring.
- Anything else goes to `unexpected_ignored`, with `rename_hints` for near-misses.

Response `200` (3-row file with one invalid age; shortened):
```json
{
  "model_version": "lr_reduced@final_v1+8aa1ec783746", "model_name": "lr_reduced",
  "threshold": 0.009752910401242721, "operating_point": "recall_0.60", "training_prevalence": 0.004114193519472953,
  "report": {
    "rows": 3, "usable_rows": 2, "excluded_rows": 1, "excluded_by_problem": {"age": 1},
    "row_errors_first_200": [{"row": 4, "problem": "age must be a number from 18 to 85 (85 = 85 or older) or null if unknown; got 200.0"}],
    "columns": {"missing": [], "identifier_like_ignored": ["row_id"], "outcome_derived_ignored": [], "unexpected_ignored": [], "rename_hints": {}, "target_present": true, "required": ["age", "…"]},
    "age_missing_rows": 1, "valid": false, "suitable_for": {"inference": true, "training": false}, "reasons": ["1 row(s) excluded by validation (see row errors)", "…"]
  },
  "predictions": [{"row": 2, "probability": 0.007356680164620414, "above_threshold": false},
                  {"row": 3, "probability": 0.0002685797162166924, "above_threshold": false}],
  "summary": {"scored": 2, "above_threshold": 0, "above_threshold_pct": 0.0},
  "note": "These are model scores, not outcomes. Any outcome column in the file was not used for scoring.",
  "disclaimer": "…", "research_only": true, "limitations": ["…"]
}
```

- `row` is the **line number in the file** (header = line 1), for CSV and XLSX alike. An invalid row is never scored:
  it appears in `row_errors_first_200` and is counted in `excluded_rows`. Only the first 200 row errors are listed;
  all of them are counted.
- If no row is usable: `422 {"detail": "no usable rows", "report": {…}}`. Missing required columns are listed in
  `report.columns.missing` and `report.reasons`.
- `POST /api/datasets/validate` returns `{"report": …, "preview": [first 10 usable records]}` and scores nothing.

### 3.3 `POST /api/documents/extract`

`multipart/form-data`, field `file`: `.pdf` (text layer; ≤ 20 pages; not encrypted; no OCR), `.docx` or `.txt`. The
route reads only `Label: value` lines with known labels. **It never returns a score.** The client must show the
values to a person, let them correct and complete them, and then send the confirmed record to `/api/predict`.

```json
{
  "file_type": "txt", "model_version": "lr_reduced@final_v1+8aa1ec783746",
  "fields": {
    "age": {"value": 63.0, "status": "explicit", "source_label": "Age", "note": ""},
    "sex": {"value": "Female", "status": "inferred", "source_label": "Sex", "note": "read 'F' as Female"},
    "race_ethnicity": {"value": null, "status": "missing", "source_label": null, "note": "not found in the document"},
    "…": "one entry per input field"
  },
  "counts": {"explicit": 2, "inferred": 2, "ambiguous": 0, "invalid": 0, "missing": 7},
  "unused_labels": [{"label": "COPD", "note": "COPD is in the full (sensitivity) feature set only: it may be a consequence of a diagnosis"}],
  "complete": false,
  "note": "Values are suggestions read from 'Label: value' lines. Review every field, fill in the missing ones and confirm before a score is computed. …"
}
```

| `status` | Meaning | Client must |
| --- | --- | --- |
| `explicit` | label and value match the schema exactly | show it, editable |
| `inferred` | mapped from a synonym (`F` → `Female`, `former smoker` → `Former`, age > 85 → 85) | ask for confirmation |
| `ambiguous` | label found but the value is unusable, or the document conflicts with itself (`value` is null) | ask for a value |
| `invalid` | e.g. age under 18 (`value` is null) | refuse or ask for correction |
| `missing` | not in the document | ask for a value or `Unknown` |

The server cannot enforce the human review, because the API is stateless. Requiring it is the frontend's job. The
bundled website does it: there is no score until the reviewed form is submitted.

### 3.4 Information routes

- `GET /health` returns `status`, `model_version`, `artifact_sha256`, `feature_set`, `operating_point`,
  `threshold`, `training_rows` and `package_version`.
- `GET /api/project` returns `title`, `question`, `target` (definition and `is_not` list), `cohort`, `data_sources`,
  `feature_sets`, `methodology`, `limitations` (manifest), `limitations_post_freeze` (4 sentences built from the
  results registry) and `disclaimer`.
- `GET /api/results` returns `{schema, built_utc, built_by, note, sources, values, experiments}`. Each `values[key]` is
  `{value, source, selector, description}`, and each source carries its SHA-256. The route returns 404 if
  `results/registry/verified_results.json` is missing.
- `GET /api/model/info` returns the manifest fields listed in the code, with no file paths. `GET /api/model/metrics`
  returns `provenance`, `cv_summary`, `cv_operating`, `test_metrics`, `test_operating`, `test_run`, `coefficients` and
  `rare_event`. Any part whose evidence file is absent in a deployment is `null`.
- `GET /api/figures/{name}` accepts these names: `cv_pr_roc`, `cv_calibration`, `cv_confusion`,
  `cv_discrimination_by_fold`, `cv_reduced_vs_full`, `cv_recent_vs_all`, `cv_threshold_transfer`, `test_pr_roc`,
  `test_calibration`, `test_confusion`, `desc_target_and_timing`, `desc_missingness`, `strategies_ap_calibration`,
  `threshold_sweep`, `calibration_strategies` and `permutation_importance`. Any other name returns 404.
- `GET /api/docs/{name}` accepts these names: `model_card`, `methodology`, `RARE_EVENT_REPORT`, `PLATFORM_GUIDE`,
  `REPRODUCIBILITY`, `TEMPORAL_VALIDATION_PROTOCOL`, `REPORTING_CHECKLIST`, `FINAL_IMPLEMENTATION_AUDIT` and
  `PRE_SUBMISSION_AUDIT`. These are fixed allow-lists, so no path from the client reaches the filesystem.

### 3.5 Contributions and admin (lifecycle)

- `POST /api/contributions` is a multipart form with the fields `file` (CSV/XLSX with a `lung_cancer` 0/1 column),
  `source` (3–200 characters), `note` (≤ 500) and `deidentified` (must be `true`). The file is validated first. It
  is stored as `pending` only if it is suitable for training: at least 50 cases and 50 non-cases, every label valid
  and no duplicate identifiers. Identifier columns are dropped before storage.
- Admin bodies:
  - `approve`/`reject`/`deploy` take `{"note": "≤ 500 characters"}`;
  - `POST /api/training/jobs` takes `{"contribution": "<12 hex>"}`.
- Lifecycle:
  - model: candidate → evaluated → approved → deployed;
  - dataset: pending → approved (immutable snapshot, hashed) | rejected (data deleted).
- Rules enforced on the server:
  - only one training job runs at a time;
  - a candidate is trained only on its own snapshot;
  - a candidate must have the baseline's input schema to be served;
  - every artifact is verified (SHA-256 and skops allow-list) before deployment;
  - final_v1's files are never written;
  - rollback to final_v1 is always allowed.
- A candidate's evaluation is on a split of its own upload. It is **not** evidence that it is better than final_v1
  for NHIS adults.

## 4. Configuration

| Variable | Default | Effect |
| --- | --- | --- |
| `MODEL_DIR` | `models/final_v1` (`/models` in Docker) | folder with `lr_reduced.skops` and `lr_reduced.json`. Verified at start-up; the service does not start without it. |
| `LCP_ADMIN_TOKEN` | unset | admin routes enabled only if at least 16 characters long. Pass it from the shell or an untracked `.env` file, never from a committed file. |
| `LCP_STATE_DIR` | `var/platform` (`/data/state` in Docker) | contributions, snapshots, candidates, registry |
| `LCP_CORS_ORIGINS` | unset | comma-separated allowed browser origins |
| `LCP_ROOT` | repository root | where `results/`, `docs/` and `data/clean/` are read from |

There is no rate limiting, user account system or TLS. Put the service behind a reverse proxy if it is ever exposed
beyond `127.0.0.1` (see `docs/DOCKER_DEPLOYMENT.md`).
