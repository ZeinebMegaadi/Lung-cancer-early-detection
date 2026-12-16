# Platform guide: website, API, uploads, candidate training

The website and the API run in one process: `api/main.py` (FastAPI) serves the API, and `web/` (plain HTML, CSS and
JavaScript, no build step) is served at `/`. Every page uses the same validation (`predict.validate`), the same
artifact pipeline and the same manifest schema as the CLI. Nothing re-encodes features in the browser.

> **Research prototype.** A score is the model's probability, on the unweighted NHIS sample scale, that an adult with
> these answers *reports a lifetime lung-cancer history*. It is not a diagnosis, a screening result or a prediction of
> future cancer. Use synthetic data, for example the files in `examples/demo/`.

## 1. Start it

```bash
# local (Python 3.13, environment from uv.lock)
$env:LCP_ADMIN_TOKEN = "choose-a-long-random-token"      # bash: export LCP_ADMIN_TOKEN=...
uv run uvicorn api.main:app --port 8000                  # http://localhost:8000
# Docker
docker compose up -d --build                              # reads LCP_ADMIN_TOKEN from your shell or a git-ignored .env
python scripts/make_demo_files.py                         # (re)creates the synthetic demo files in examples/demo/
```

Without `LCP_ADMIN_TOKEN` (at least 16 characters), the public pages work and administration is disabled (HTTP 503).

## 2. Website user guide

| Page | What it does | Where the numbers come from |
| --- | --- | --- |
| **Overview** | research question, target definition (and what it is not), cohort and class balance, data sources, feature sets, methodology, limitations | `config.py`, the model manifest |
| **Performance** | the deployed model's identity; CV vs internal-test metrics; decisions at the frozen threshold; confusion matrix; saved PR, ROC and calibration figures; interactive threshold explorer; feature-set ablation; rare-event strategy comparison; permutation importance and coefficients; subgroup table | `results/final_v1/**` and `results/rare_event_v1/**`. Every block is tagged **CV**, **internal test** or **training OOF**; curves are the saved figures, never redrawn from summaries |
| **Predict** | a form grouped by topic, with a definition for every field; returns the score, its ratio to training prevalence, the decision at the threshold, and a per-field explanation | live model |
| **Document** | upload a PDF, DOCX or TXT → suggested values, each marked *explicit / inferred / ambiguous / invalid / missing* → you edit and tick "I have reviewed every value" → only then can you score | live model, after your confirmation |
| **Batch** | CSV/XLSX → validation report (missing and ignored columns, invalid values per field, row errors with file line numbers, label summary) → scores, distribution, downloadable CSV | live model |
| **Contribute data** | submit a *labelled* dataset for possible future training; it is stored as *pending* and nothing is trained | validation report |
| **Admin** | review contributions, approve one into an immutable snapshot, train a candidate, read its experiment report, approve, deploy, roll back; model version history | registry |
| **Documentation** | this guide, the rare-event report, the model card, methodology, reproducibility, the TRIPOD+AI checklist, the temporal-validation protocol, the audit, and the data dictionary | `docs/*.md`, `data/clean/data_dictionary.csv` |

The header always shows the model that is serving and its threshold. Three things are kept apart throughout:

- a **probability** (the model's score);
- a **decision** (above or below the research threshold);
- an **evaluation metric** (with its source tag).

## 3. Input schema (approved model)

There are 11 fields, defined by the manifest `input_schema`. The definitions are in `uploads.FIELD_HELP` and the data
dictionary.

| Field | Values |
| --- | --- |
| `age` | 18–85 (85 = 85 or older); empty means unknown and is imputed with the training median (54) |
| `sex` | Female, Male, Unknown |
| `race_ethnicity` | White, Hispanic, Black, Asian, AIAN, AIAN and other, Other or multiple (no Unknown) |
| `education` | Less than high school, High school / GED, Some college, Bachelor, Graduate, Unknown |
| `income_group` | Below poverty, Low, Middle, High (family income ÷ poverty line: <1, 1–2, 2–4, 4+; no Unknown) |
| `smoking_status` | Never, Former, Current, Unknown (the model uses ever vs never) |
| `ever_ecigarette`, `asthma`, `hypertension`, `heart_disease`, `diabetes` | No, Yes, Unknown |

Optional target column for contributions: `lung_cancer`, where 1 = ever told by a doctor they had lung cancer (NHIS
`CANEV_A` + `LUNGCAN_A`) and 0 = not.

## 4. Dataset upload guide (Batch and Contribute)

- **Format.** CSV (UTF-8) or XLSX (first sheet), at most 5 MB and 50,000 rows, one header row. Column names must match
  the field names exactly; a case or spelling near-miss produces a *rename hint*.
- **Values.** Use the labels in §3 exactly. Write `Unknown` where allowed. An empty categorical cell is invalid, because
  the system will not guess an answer. An empty age is allowed.
- **Ignored, reported, never returned or stored:**
  - identifier-like columns (`id`, `person_id`, `name`, `dob`, `mrn`, `email`, …), which are used only to detect
    duplicate people;
  - outcome-derived columns (`CANEV_A`, `LUNGCAN_A`, `age_at_diagnosis`, …);
  - any other unexpected column.
- **Invalid rows** are excluded, counted by field and listed with their file line numbers (first 200). Nothing is
  dropped silently.
- **Identical answer patterns** are reported but kept: with 11 coarse fields, different people often answer
  identically.
- **Suitable for inference** means at least one usable row. **Suitable for training** means all of the following:
  - a `lung_cancer` column;
  - every usable row labelled 0 or 1;
  - at least 50 cases and 50 non-cases;
  - no duplicate identifiers.
- **Class balance.** The report shows the counts, the prevalence and a *severe imbalance* flag (minority class under
  10%).

## 5. Document upload guide

- **Formats.** PDF with a text layer (OCR is not supported), DOCX, or TXT; at most 5 MB, 20 PDF pages.
- **What is read.** Only `Label: value` lines with a recognised label are read. For example, `Age: 67`, `Sex: F`,
  `Smoking status: Former` and `High blood pressure: Yes` are read. Free text is never interpreted.
- **Status of each field:**
  - *explicit*: the value matches the schema exactly;
  - *inferred*: the value was mapped from a synonym (`F` → Female, `ex-smoker` → Former, `67 years` → 67, an age over
    85 → 85); check it;
  - *ambiguous*: unrecognised (for example `Income: $52,000`, which cannot be converted without household size) or
    conflicting;
  - *invalid*: for example an age under 18;
  - *missing*: not in the document.
- **Labels the model does not use** (COPD, pack-years, BMI, …) are listed with the reason.
- **No score without confirmation.** `POST /api/documents/extract` never computes a score. The page scores only after
  you have reviewed and completed every field, through `/api/predict`. A clinical document is not an NHIS interview:
  the same words can have different definitions.

## 6. Training guide (administrators)

```text
Contribute (any user)  ->  pending          validated, identifiers dropped, stored under LCP_STATE_DIR
Approve (admin)        ->  snapshot         content-addressed copy (SHA-256), read-only, never edited
Train (admin)          ->  candidate        one job at a time; refuses unapproved data
                       ->  evaluated        report: CV on the snapshot's 80% part, one score on its 20% part,
                                            and the deployed model scored on the same 20%
Approve model (admin)  ->  approved
Deploy (admin)         ->  deployed         the server swaps to it; the previous model becomes 'approved'
Roll back (admin)      ->  final_v1 deployed again (always allowed; final_v1 files are never written)
```

- **Procedure.** The candidate uses exactly final_v1's procedure: unweighted L2 logistic regression on the reduced
  features, C by 5-fold CV log-loss, threshold at OOF recall ≥ 0.60. The rare-event study (docs/RARE_EVENT_REPORT.md)
  is why no weighting or resampling is used.
- **No mixing.** A candidate is trained **only on its snapshot**, never mixed with NHIS rows. Uploaded data may come
  from a different population with different definitions. A dataset with a different target (for example incident
  cancer) is a different research question and must not go through this workflow.
- **Same schema required.** Deploying requires a model with the same input schema as final_v1, checked at load. The
  artifact is verified (SHA-256, skops type allow-list, scikit-learn/skops versions) on every load.
- **Reading the report.**
  - The report gives 95% bootstrap intervals for the candidate's AP and for its paired AP difference against the
    deployed model. With a few dozen test cases these intervals are wide; read them, not the point estimates.
  - A candidate that scores higher on its own synthetic or uploaded data than final_v1 does is expected, and says
    nothing about NHIS adults. Approve only data that share NHIS definitions.
  - The system checks that labels are coded 0/1. It cannot check that they *mean* "ever told by a doctor of lung
    cancer"; the submitter's source description is the only evidence.
- **What this evaluation is not.** It is a single internal split of the uploaded data, with the model held fixed in
  the bootstrap. Candidate and deployed model are never compared on a common, untouched benchmark from the intended
  population. A promotion decision that means anything for NHIS adults would need such a benchmark: for example, the
  pre-registered NHIS 2024–2025 temporal set, scored once for both models. This is not implemented, so **"approve"
  and "deploy" here demonstrate a governed lifecycle; they do not validate a better model.**
- **Reset.** To discard all local platform state, delete `LCP_STATE_DIR` (default `var/platform/`; in Docker, the
  `platform-state` volume). final_v1 is unaffected.

## 7. API reference

The complete contract (schemas, examples, status codes, configuration) is [API_REFERENCE.md](API_REFERENCE.md).
Repository developers and AI agents should read `docs/AI_AGENT_HANDOFF.md` for current integration instructions;
that handoff is not exposed by the website's documentation API. Since 2026-12-15 every score also carries
`model_name`, `research_only: true` and a short `limitations` list. Uploads need a `Content-Length` header (411
otherwise). Unexpected errors return `{"detail": "internal error"}`. Cross-origin browser access is off unless
`LCP_CORS_ORIGINS` is set.

Interactive documentation: `/docs` (Swagger UI) and `/openapi.json`. *Admin* = header `Authorization: Bearer <LCP_ADMIN_TOKEN>`.

| Method and path | Access | Purpose |
| --- | --- | --- |
| `GET /health` | public | serving model version, SHA-256, threshold (unchanged from v1.0) |
| `POST /predict` | public | one record → score and decision (unchanged from v1.0) |
| `GET /api/project` | public | research overview, target, cohort, sources, feature sets, limitations |
| `GET /api/schema` | public | fields, categories, help text, groups, limits |
| `GET /api/model/info` | public | serving model manifest (no file paths) |
| `GET /api/model/metrics` | public | saved CV, test, coefficient and rare-event evidence, with provenance |
| `GET /api/figures/{name}` | public | allow-listed saved PNG figures |
| `GET /api/docs/{name}`, `GET /api/data-dictionary` | public | allow-listed documents and the dictionary |
| `POST /api/predict` | public | `/predict` + per-field explanation + missing-value rule |
| `POST /api/documents/extract` | public | multipart `file` (pdf/docx/txt) → suggested values with status; **no score** |
| `POST /api/datasets/validate` | public | multipart `file` (csv/xlsx) → validation report + 10-row preview |
| `POST /api/predict/batch` | public | multipart `file` → report + per-row scores (file line numbers) + summary |
| `POST /api/contributions` | public | multipart `file`, `source`, `note`, `deidentified=true` → pending contribution |
| `GET /api/contributions`, `GET /api/contributions/{id}`, `GET /api/datasets/{id}/validation` | admin | list, or one with its validation report |
| `POST /api/contributions/{id}/approve` or `/reject` | admin | snapshot, or delete the data (provenance kept) |
| `POST /api/training/jobs` `{"contribution": id}` | admin | start one candidate job (409 if one is running) |
| `GET /api/training/jobs`, `GET /api/training/jobs/{id}`, `GET /api/experiments` | admin | job status, log and report |
| `GET /api/models`, `GET /api/models/{version}` | public | registry, version history, manifests |
| `POST /api/models/{version}/approve` or `/deploy` | admin | lifecycle steps; deploy verifies the artifact before switching |

Errors: 400 for a bad file, 401 or 503 for admin access, 404, 409 for a lifecycle conflict, 413 for a request over
5 MB, 422 for invalid input with field-level messages, and 500 with a generic message only.

## 8. Security, privacy and retention

- **Uploads are checked by content, not just extension.** PDF headers are checked; DOCX and XLSX zip structures are
  checked, and archives that expand beyond 50 MB are refused; CSV and TXT must be UTF-8 without binary bytes. Size,
  row and page limits apply. Files are parsed in memory and are never executed. XML is parsed with the standard parser
  (no external entities).
- **Retention:**
  - documents and batch files are never written to disk by the application, and are discarded after the response.
    Since 2026-12-15 the framework is also kept from spooling uploads of 1–5 MB to a temporary file. Before that,
    Starlette wrote such uploads to a temp file for the duration of the request;
  - contributions keep only validated schema columns plus the label, never the original file or identifiers;
  - rejected contributions' data are deleted, and only their provenance is kept;
  - approved snapshots are kept read-only until an administrator deletes the state folder.
- **Logs** hold event names, sizes and counts, never uploaded values or document text (tested).
- **State** lives outside the static web folder: `LCP_STATE_DIR`, git-ignored, a Docker volume. Contribution and job
  ids are hex and validated, so no path is built from user input.
- **Model loading.** Only artifacts this code produced are loaded: SHA-256, skops type allow-list and version guard.
  Uploaded model files are not accepted.
- **Admin.** A bearer token, compared in constant time, from an environment variable. There are no secrets in the
  repository. Docker publishes on 127.0.0.1 only.
- **Not provided.** Accounts, rate limiting, TLS and audit-grade access logs are not provided. This is a local research
  demonstration. Before any network exposure, put it behind an authenticating TLS proxy and add rate limiting. Real
  health records need ethics approval, a data-protection basis and governance that this project does not have.
- **No ethics approval, clinical authorisation or regulatory certification exists** for this project.
