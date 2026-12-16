"""FastAPI research service and website backend.

    uvicorn api.main:app --port 8000          (MODEL_DIR = folder holding lr_reduced.skops + lr_reduced.json)

Original endpoints (unchanged): GET /health, POST /predict.
Website API (all under /api; documented at /docs):
  public    GET  project, schema, model/info, model/metrics, figures/{name}, docs/{name}, data-dictionary, models,
                 models/{version}
            POST predict (+ explanation), documents/extract (no score), datasets/validate, predict/batch,
                 contributions (stored as 'pending' only if suitable for training; never trains anything)
  admin     GET  contributions, contributions/{id}, training/jobs, training/jobs/{id}
  (Bearer)  POST contributions/{id}/approve|reject, training/jobs, models/{version}/approve, models/{version}/deploy
The website itself (web/) is served at /.

Administration is disabled unless LCP_ADMIN_TOKEN (>= 16 characters) is set. Uploaded files are read in memory
(multipart bodies up to the size limit are not spooled to disk), never written to disk by this code except an accepted
contribution in the state folder, and never logged; logs hold event names and counts only. Cross-origin browser access
is off unless LCP_CORS_ORIGINS lists the allowed origins (comma-separated). Full contract: docs/API_REFERENCE.md.
"""

import hmac
import json
import logging
import math
import os
import sys
import time
from pathlib import Path
from typing import Literal

import pandas as pd
from fastapi import Depends, FastAPI, File, Form, Header, HTTPException, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, JSONResponse, PlainTextResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, ConfigDict, Field, create_model
from starlette.formparsers import MultiPartParser

from lung_cancer_pipeline import __version__, registry, uploads
from lung_cancer_pipeline import config as C
from lung_cancer_pipeline import predict as P
from lung_cancer_pipeline.model import contributions


class JsonFormatter(logging.Formatter):
    def format(self, r):
        return json.dumps(
            {
                "ts": self.formatTime(r, "%Y-%m-%dT%H:%M:%S"),
                "level": r.levelname,
                "logger": r.name,
                "event": r.getMessage(),
                **getattr(r, "extra_fields", {}),
            }
        )


handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(JsonFormatter())
log = logging.getLogger("lcp.api")
log.handlers, log.propagate = [handler], False
log.setLevel(logging.INFO)


def _event(msg, **fields):
    log.info(msg, extra={"extra_fields": fields})


# ------------------------------------------------------------------------------------------------- models
BASELINE = P.load()  # verified (SHA-256 + skops allow-list + versions) at start-up: no service without it
SCHEMA = BASELINE.schema


def _load_version(version):
    """A registered model, verified on load. The baseline comes from MODEL_DIR; candidates from the state folder."""
    reg = registry.registry(BASELINE.manifest)
    if version == BASELINE.manifest["model_version"]:
        return BASELINE
    m = P.load(registry.candidate_dir(version, reg))
    if m.schema != SCHEMA:  # model-version compatibility: same inputs, same encoding
        raise ValueError(f"{version}: input schema differs from the baseline's; refusing to serve it")
    return m


MODEL = _load_version(registry.registry(BASELINE.manifest)["deployed"])
for _jid in registry.recover_interrupted_jobs():
    log.warning("training job interrupted by a restart; marked failed", extra={"extra_fields": {"job": _jid}})
MAN = MODEL.manifest
LO, HI = SCHEMA["age_range"]
_event("model loaded", model_version=MAN["model_version"], artifact_sha256=MAN["artifact_sha256"])

_fields = {
    "age": (
        float | None,
        Field(
            ...,
            ge=LO,
            le=HI,
            description=f"age at interview, {LO}-{HI} ({HI} = {HI} or older); null if unknown",
            examples=[62],
        ),
    )
}
for f, allowed in SCHEMA["categories"].items():
    _fields[f] = (Literal[tuple(allowed)], Field(..., examples=[allowed[0]]))
PredictRequest = create_model("PredictRequest", __config__=ConfigDict(extra="forbid", strict=True), **_fields)


# Short, fixed limitations returned with every score (the full list: GET /api/project).
KEY_LIMITATIONS = [
    "Research output only: not a diagnosis, not a screening result and not a clinically validated individual risk.",
    "Estimates whether an adult with these answers REPORTS a lifetime lung-cancer history (cross-sectional survey); "
    "it does not predict future cancer.",
    "A score below the threshold does not rule out lung cancer: the model relies almost entirely on age and smoking "
    "and flags almost no never-smokers.",
    "Probabilities are on the unweighted NHIS sample scale and are not calibrated within age bands (over-predicted "
    "under 50).",
]


class PredictResponse(BaseModel):
    model_version: str
    model_name: str = Field(description="model identifier inside the version (the approved model: lr_reduced)")
    probability: float = Field(ge=0, le=1)
    operating_point: str
    threshold: float
    above_threshold: bool
    training_prevalence: float
    ratio_to_training_prevalence: float
    interpretation: str
    disclaimer: str
    research_only: Literal[True] = True
    limitations: list[str] = Field(description="short, fixed list; the full list is in GET /api/project")


app = FastAPI(
    title="Lung-cancer history research model",
    version=__version__,
    description="Cross-sectional research model (NHIS 2019-2023): estimated probability that an adult with "
    "these survey answers REPORTS a lifetime lung-cancer history. Not a diagnostic, screening "
    "or early-detection tool; not a prediction of future cancer.",
)

MAX_BODY = uploads.MAX_BYTES + 64 * 1024  # file + form overhead
MultiPartParser.spool_max_size = MAX_BODY  # keep an accepted upload in memory (Starlette spools > 1 MB to a temp file)

_origins = [o.strip() for o in os.environ.get("LCP_CORS_ORIGINS", "").split(",") if o.strip()]
if _origins:  # off by default: the bundled website is same-origin
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_origins,
        allow_methods=["GET", "POST"],
        allow_headers=["Authorization", "Content-Type"],
    )


@app.middleware("http")
async def access_log(request: Request, call_next):
    t = time.perf_counter()
    size = request.headers.get("content-length")
    multipart = request.headers.get("content-type", "").startswith("multipart/")
    if size and size.isdigit() and int(size) > MAX_BODY:
        response = JSONResponse(status_code=413, content={"detail": "request too large (limit 5 MB per file)"})
    elif multipart and not (size and size.isdigit()):  # an unbounded (chunked) upload could exceed the limit
        response = JSONResponse(status_code=411, content={"detail": "file uploads need a Content-Length header"})
    else:
        response = await call_next(request)
    if not request.url.path.startswith("/api"):  # website files: revalidate (ETag) so an update is never served stale
        response.headers.setdefault("Cache-Control", "no-cache")
    _event(
        "request",
        method=request.method,
        path=request.url.path,
        status=response.status_code,
        ms=round(1000 * (time.perf_counter() - t), 1),
    )
    return response


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError):
    errors = [{"field": ".".join(str(x) for x in e["loc"][1:]) or "body", "problem": e["msg"]} for e in exc.errors()]
    _event("rejected input", errors=errors)
    return JSONResponse(status_code=422, content={"detail": "invalid input", "errors": errors})


@app.exception_handler(Exception)
async def unexpected(request: Request, exc: Exception):
    # never return internals (paths, data) to the client; log the exception type only
    log.error("unhandled error", extra={"extra_fields": {"path": request.url.path, "error": type(exc).__name__}})
    return JSONResponse(status_code=500, content={"detail": "internal error"})


@app.exception_handler(uploads.UploadError)
async def bad_upload(request: Request, exc: uploads.UploadError):
    _event("rejected upload", path=request.url.path)  # the message may describe content: not logged
    return JSONResponse(status_code=400, content={"detail": str(exc)})


# ------------------------------------------------------------------------------------------------- original API
@app.get("/health", tags=["service"])
def health():
    return {
        "status": "ok",
        "model_version": MAN["model_version"],
        "artifact_sha256": MAN["artifact_sha256"],
        "feature_set": MAN["feature_set"]["name"],
        "operating_point": MAN["operating_point"],
        "threshold": MAN["thresholds"][MAN["operating_point"]],
        "training_rows": MAN["training_data"]["rows"],
        "package_version": __version__,
    }


def _score(records):
    """The single scoring path of every API route: shared validation + the served artifact's own pipeline."""
    meta = {"model_name": MAN["model_name"], "research_only": True, "limitations": KEY_LIMITATIONS}
    return [o | meta for o in P.predict(MODEL, records)]


@app.post("/predict", response_model=PredictResponse, tags=["prediction"])
def predict(req: PredictRequest):
    """Score one adult (original endpoint; same model and validation as /api/predict, without the explanation)."""
    try:
        return _score([req.model_dump()])[0]
    except ValueError as e:  # second, identical check in the shared validator
        return JSONResponse(status_code=422, content={"detail": "invalid input", "errors": [{"problem": str(e)}]})


# ------------------------------------------------------------------------------------------------- helpers
ADMIN_TOKEN = os.environ.get("LCP_ADMIN_TOKEN", "")
RES = C.ROOT / "results"
FIGURES = {
    **{
        n: RES / "final_v1" / "figures" / f"{n}.png"
        for n in (
            "cv_pr_roc",
            "cv_calibration",
            "cv_confusion",
            "cv_discrimination_by_fold",
            "cv_reduced_vs_full",
            "cv_recent_vs_all",
            "cv_threshold_transfer",
            "test_pr_roc",
            "test_calibration",
            "test_confusion",
            "desc_target_and_timing",
            "desc_missingness",
        )
    },
    **{
        n: RES / "rare_event_v1" / "figures" / f"{n}.png"
        for n in ("strategies_ap_calibration", "threshold_sweep", "calibration_strategies", "permutation_importance")
    },
}
DOCS = {
    n: C.ROOT / "docs" / f"{n}.md"
    for n in (
        "model_card",
        "methodology",
        "RARE_EVENT_REPORT",
        "PLATFORM_GUIDE",
        "REPRODUCIBILITY",
        "TEMPORAL_VALIDATION_PROTOCOL",
        "REPORTING_CHECKLIST",
        "FINAL_IMPLEMENTATION_AUDIT",
        "PRE_SUBMISSION_AUDIT",
    )
}


def require_admin(authorization: str = Header(default="")):
    if len(ADMIN_TOKEN) < 16:
        raise HTTPException(503, "administration is disabled on this server (LCP_ADMIN_TOKEN not set)")
    if not hmac.compare_digest(authorization.encode(), f"Bearer {ADMIN_TOKEN}".encode()):
        raise HTTPException(401, "administrator token required")


def _clean(v):
    if isinstance(v, float) and not math.isfinite(v):
        return None
    if hasattr(v, "item"):
        return _clean(v.item())
    return v


def _rows(path, query=None, cols=None):
    """CSV -> JSON-safe records, or None when the evidence file is not available in this deployment."""
    if not path.exists():
        return None
    d = pd.read_csv(path)
    if query:
        d = d.query(query)
    if cols:
        d = d[[c for c in cols if c in d.columns]]
    return [{k: _clean(v) for k, v in r.items()} for r in d.to_dict("records")]


async def _read(file, kinds):
    raw = await file.read(uploads.MAX_BYTES + 1)
    return uploads.sniff(file.filename, raw, kinds), raw


def _explain(model, rec):
    """Per input field: contribution to the log-odds relative to the average training adult (logistic models)."""
    pipe = model.pipe
    if type(pipe.named_steps.get("model")).__name__ != "LogisticRegression":
        return None
    X = pd.DataFrame([rec], columns=model.schema["fields"])
    X["age"] = pd.to_numeric(X["age"], errors="coerce").astype(float)
    contrib, intercept = contributions(pipe, X)
    by_field = {}
    for col, v in contrib.iloc[0].items():
        field = next(f for f in ["smoking_ever", *model.schema["fields"]] if col == f or col.startswith(f + "_"))
        field = "smoking_status" if field == "smoking_ever" else field
        by_field[field] = by_field.get(field, 0.0) + float(v)
    return {
        "intercept": intercept,
        "contributions": sorted(
            ({"field": f, "log_odds": v} for f, v in by_field.items()), key=lambda r: -abs(r["log_odds"])
        ),
        "note": "Each value is the field's coefficient x its standardised value: how far this answer moves the "
        "model's log-odds from the average training adult. It describes the model's arithmetic, not a cause, and "
        "correlated answers share credit.",
    }


# ------------------------------------------------------------------------------------------------- public website API
def _registry():
    """results/registry/verified_results.json (scripts/build_results_registry.py): every value read from a saved
    output, with its source file and hash. None if the registry has not been built."""
    path = RES / "registry" / "verified_results.json"
    return json.loads(path.read_text()) if path.exists() else None


def post_freeze_limitations():
    """Limitations found after final_v1 was frozen (training out-of-fold analyses), worded from registry values so
    the website and the report cannot quote different numbers."""
    reg = _registry()
    if reg is None:
        return ["Post-freeze analyses are listed in the research report (results registry not built here)."]
    v = {k: x["value"] for k, x in reg["values"].items()}
    return [
        f"Calibrated overall but not within age bands (training out-of-fold check): observed/expected "
        f"{v['ageband.18_49.oe']:.2f} at ages 18-49 (only {v['ageband.18_49.cases']} cases; over-predicted under every band "
        f"boundary tested) and "
        f"{v['ageband.65_74.oe']:.2f} at 65-74 (not robust to survey weighting). More "
        f"flexible age terms reduce it without improving log-loss; the cause is not established. Probabilities for "
        f"single age groups, especially under 50, should not be read at face value.",
        f"At the frozen threshold, recall is lower for high-income cases ({v['income.high.recall']:.2f}, 95% "
        f"{v['income.high.recall_lo']:.2f}-{v['income.high.recall_hi']:.2f}, {v['income.high.cases']} cases) than for "
        f"the other income groups combined ({v['income.high_vs_others.recall_others']:.2f}); difference "
        f"{v['income.high_vs_others.difference']:+.2f} (95% {v['income.high_vs_others.diff_lo']:+.2f} to "
        f"{v['income.high_vs_others.diff_hi']:+.2f}). It recurs in every cross-validation repetition, which re-use the "
        f"same cases, so it is not tied to one split; the interval also excludes zero with survey weights and PSU "
        f"clustering. Post hoc and descriptive: not a cause and not a fairness assessment.",
        f"Only {v['never_smokers.tp']} of {v['never_smokers.cases']} never-smoking cases are flagged: the model relies "
        f"almost entirely on age and smoking. A low score does not rule out a lung-cancer history, especially for a "
        f"never-smoker.",
        f"{v['race.groups_under_20_cases']} race/ethnicity groups have fewer than 20 cases and cannot be assessed; "
        f"subgroup results are exploratory and mostly unweighted.",
    ]


@app.get("/api/results", tags=["project information"])
def results_registry():
    """The results registry: verified values with their sources, and the master experiment table."""
    reg = _registry()
    if reg is None:
        raise HTTPException(404, "results registry not built (python scripts/build_results_registry.py)")
    return reg


@app.get("/api/project", tags=["project information"])
def project():
    rows, cases = C.EXPECTED["all"]
    return {
        "title": "Adults reporting a lung-cancer history: a cross-sectional research model (NHIS 2019-2023)",
        "midterm_title": "Lung Cancer Risk Factors in US Adults",
        "question": "How well do survey answers identify adults who REPORT having ever been told they had lung "
        "cancer, and how much of that depends on answers that may be consequences of the diagnosis?",
        "target": {
            "name": "lung_cancer",
            "definition": "CANEV_A == 1 and LUNGCAN_A == 1: ever told by a doctor they had lung cancer "
            "(refused / unknown answers removed)",
            "type": "retrospective, cross-sectional, self-reported LIFETIME history (prevalent survivors)",
            "is_not": [
                "prediction of future (incident) lung cancer",
                "early detection",
                "radiology-based detection",
                "a diagnostic or screening tool",
            ],
        },
        "cohort": {
            "all": {"adults": rows, "cases": cases, "prevalence": cases / rows},
            "train": dict(zip(("adults", "cases"), C.EXPECTED["train"], strict=True)),
            "test": dict(zip(("adults", "cases"), C.EXPECTED["test"], strict=True)),
            "note": "Corrected modelling cohort: 2020 re-interviews of 2019 adults removed (one row per person). "
            "The midterm report's population (before this correction) is larger and must not be mixed with these "
            "counts.",
        },
        "data_sources": [
            {"name": "NHIS adult public-use files 2019-2023 (CDC/NCHS)", "use": "all model inputs and the outcome"},
            {"name": "EPA AirData PM2.5", "use": "midterm EDA; regional context, excluded from the model"},
            {"name": "CDC BRFSS smoking prevalence", "use": "midterm EDA; regional context, excluded from the model"},
            {"name": "US Cancer Statistics incidence", "use": "midterm EDA; regional context, excluded from the model"},
        ],
        "feature_sets": {k: {"columns": v, "note": C.FEATURE_SET_NOTES[k]} for k, v in C.FEATURE_SETS.items()},
        "regional_excluded": C.REGIONAL_EXCLUDED,
        "midterm_feature_count_note": "The midterm report's 38-column model-ready table is not what the approved model "
        "uses: final_v1 uses 11 input fields (39 one-hot/numeric matrix columns).",
        "methodology": [
            "Midterm: integration, cleaning, EDA, hypothesis tests, feature engineering, PCA (report/).",
            "Corrected cohort and participant-level 80/20 split, fixed before modelling.",
            "Repeated nested grouped cross-validation on training rows only (5 folds x 5 repetitions).",
            "C by log-loss; thresholds on training out-of-fold predictions; one final fit; frozen artifact.",
            "One held-out test evaluation (2026-12-03); never repeated.",
            "Rare-event strategy study on training rows only (results/rare_event_v1).",
        ],
        "limitations": MAN.get("limitations", []),
        # found after the artifact was frozen (training rows only); the manifest itself is never edited
        "limitations_post_freeze": post_freeze_limitations(),
        "disclaimer": C.DISCLAIMER,
    }


@app.get("/api/schema", tags=["prediction"])
def schema():
    return {
        "model_version": MAN["model_version"],
        "fields": SCHEMA["fields"],
        "age_range": SCHEMA["age_range"],
        "categories": SCHEMA["categories"],
        "missing": SCHEMA.get("missing"),
        "help": uploads.FIELD_HELP,
        "groups": uploads.GROUPS,
        "target_column": uploads.TARGET,
        "limits": {"max_mb": uploads.MAX_BYTES // (1024 * 1024), "max_rows": uploads.MAX_ROWS},
    }


@app.get("/api/model/info", tags=["model information"])
def model_info():
    keep = ("model_version", "model_name", "role", "status", "created_utc", "model", "feature_set", "training_data",
            "thresholds", "operating_point", "threshold_policy", "cv_evaluation", "versions", "limitations",
            "disclaimer", "artifact_sha256")  # fmt: skip
    info = {k: MAN.get(k) for k in keep}
    info["training_data"] = {k: v for k, v in (MAN.get("training_data") or {}).items() if "file" not in k}
    return info


@app.get("/api/model/metrics", tags=["model information"])
def model_metrics():
    cv, te, rare = RES / "final_v1" / "cv", RES / "final_v1" / "test", RES / "rare_event_v1"
    test_run = json.loads((te / "test_run.json").read_text()) if (te / "test_run.json").exists() else None
    return {
        "model_version": BASELINE.manifest["model_version"],
        "provenance": {
            "cv": "repeated nested grouped CV, training rows only (111,565 adults, 459 cases), 25 outer folds; "
            "mean (SD) over folds",
            "test": "internal held-out test (27,962 adults, 111 cases), evaluated ONCE on "
            f"{(test_run or {}).get('evaluated_utc', 'n/a')}; 95% intervals by bootstrap",
            "rare_event": "training rows only, same folds as final_v1's CV (results/rare_event_v1)",
            "external": "no external or temporal validation has been performed",
        },
        "cv_summary": _rows(
            cv / "summary.csv",
            "cohort == 'all'",
            [
                "analysis",
                "model",
                "feature_set",
                "folds",
                "ap_mean",
                "ap_sd",
                "roc_auc_mean",
                "roc_auc_sd",
                "cal_slope_mean",
                "cal_intercept_mean",
                "oe_ratio_mean",
                "brier_mean",
                "scaled_brier_mean",
                "prevalence_mean",
            ],
        ),  # fmt: skip
        "cv_operating": _rows(
            cv / "operating_summary.csv",
            "cohort == 'all'",
            [
                "analysis",
                "operating_point",
                "folds",
                "flagged_pct_mean",
                "precision_mean",
                "precision_sd",
                "recall_mean",
                "recall_sd",
                "specificity_mean",
                "f1_mean",
                "rep0_tp_sum",
                "rep0_fp_sum",
                "rep0_fn_sum",
                "rep0_tn_sum",
            ],
        ),  # fmt: skip
        "test_metrics": _rows(
            te / "test_metrics.csv",
            None,
            [
                "model",
                "role",
                "subset",
                "n",
                "cases",
                "prevalence",
                "ap",
                "ap_row_lo",
                "ap_row_hi",
                "roc_auc",
                "roc_auc_row_lo",
                "roc_auc_row_hi",
                "oe_ratio",
                "cal_intercept",
                "cal_slope",
                "brier",
                "scaled_brier",
                "model_version",
            ],
        ),  # fmt: skip
        "test_operating": _rows(
            te / "test_operating_points.csv",
            "subset == 'all'",
            [
                "model",
                "operating_point",
                "threshold",
                "primary",
                "tp",
                "fp",
                "fn",
                "tn",
                "flagged_pct",
                "precision",
                "precision_row_lo",
                "precision_row_hi",
                "recall",
                "recall_row_lo",
                "recall_row_hi",
                "specificity",
                "f1",
            ],
        ),  # fmt: skip
        "test_run": test_run,
        "coefficients": _rows(RES / "final_v1" / "final" / "coefficients_lr_reduced.csv"),
        "rare_event": {
            "strategies": _rows(rare / "strategy_summary.csv"),
            "threshold_sweep": _rows(rare / "threshold_sweep_final_v1.csv"),
            "subgroups": _rows(rare / "subgroups_final_v1.csv"),
            "permutation_importance": _rows(rare / "permutation_importance_final_v1.csv"),
            "run": json.loads((rare / "run.json").read_text()) if (rare / "run.json").exists() else None,
        },
    }


@app.get("/api/figures/{name}", tags=["project information"])
def figure(name: str):
    path = FIGURES.get(name)
    if path is None or not path.exists():
        raise HTTPException(404, "figure not available")
    return FileResponse(path, media_type="image/png")


@app.get("/api/docs/{name}", response_class=PlainTextResponse, tags=["project information"])
def doc(name: str):
    path = DOCS.get(name)
    if path is None or not path.exists():
        raise HTTPException(404, "document not available")
    return PlainTextResponse(path.read_text(encoding="utf-8"), media_type="text/markdown; charset=utf-8")


@app.get("/api/data-dictionary", tags=["project information"])
def data_dictionary():
    rows = _rows(C.ROOT / "data" / "clean" / "data_dictionary.csv")
    if rows is None:
        raise HTTPException(404, "data dictionary not available")
    return rows


@app.post("/api/predict", tags=["prediction"])
def predict_explained(req: PredictRequest):
    rec = req.model_dump()
    try:
        out = _score([rec])[0]
    except ValueError as e:
        return JSONResponse(status_code=422, content={"detail": "invalid input", "errors": [{"problem": str(e)}]})
    return out | {"explanation": _explain(MODEL, rec), "missing_handling": SCHEMA.get("missing")}


@app.post("/api/documents/extract", tags=["documents and datasets"])
async def extract_document(file: UploadFile = File(...)):
    """Read one person's answers from a PDF / DOCX / TXT. Returns suggested values with their status; it never
    computes a score: the reviewed values must be sent to /api/predict."""
    kind, raw = await _read(file, uploads.DOCUMENT_KINDS)
    result = uploads.extract_fields(uploads.text_of(kind, raw), SCHEMA)
    _event("document extracted", kind=kind, bytes=len(raw), counts=result["counts"])
    return {"file_type": kind, "model_version": MAN["model_version"], **result}


@app.post("/api/datasets/validate", tags=["documents and datasets"])
async def validate_dataset(file: UploadFile = File(...)):
    kind, raw = await _read(file, uploads.DATASET_KINDS)
    report, records, _, _ = uploads.validate_dataset(uploads.table_of(kind, raw), SCHEMA, MAN["model_version"])
    _event("dataset validated", kind=kind, rows=report["rows"], usable=report["usable_rows"])
    return {"report": report, "preview": records[:10]}


@app.post("/api/predict/batch", tags=["prediction"])
async def predict_batch(file: UploadFile = File(...)):
    kind, raw = await _read(file, uploads.DATASET_KINDS)
    report, records, _, lines = uploads.validate_dataset(uploads.table_of(kind, raw), SCHEMA, MAN["model_version"])
    if not records:
        return JSONResponse(status_code=422, content={"detail": "no usable rows", "report": report})
    out = _score(records)
    preds = [
        {"row": r, "probability": o["probability"], "above_threshold": o["above_threshold"]}
        for r, o in zip(lines, out, strict=True)
    ]
    flagged = sum(p["above_threshold"] for p in preds)
    _event("batch scored", kind=kind, rows=report["rows"], scored=len(preds))
    return {
        "model_version": MAN["model_version"],
        "model_name": MAN["model_name"],
        "threshold": MAN["thresholds"][MAN["operating_point"]],
        "operating_point": MAN["operating_point"],
        "training_prevalence": MAN["training_data"]["prevalence"],
        "report": report,
        "predictions": preds,
        "summary": {
            "scored": len(preds),
            "above_threshold": flagged,
            "above_threshold_pct": 100 * flagged / len(preds),
        },
        "note": "These are model scores, not outcomes. Any outcome column in the file was not used for scoring.",
        "disclaimer": C.DISCLAIMER,
        "research_only": True,
        "limitations": KEY_LIMITATIONS,
    }


@app.post("/api/contributions", tags=["contributions"])
async def contribute(
    file: UploadFile = File(...),
    source: str = Form(..., min_length=3, max_length=200),
    note: str = Form("", max_length=500),
    deidentified: bool = Form(...),
):
    """Submit a LABELLED dataset for possible future training. Nothing is trained; an administrator reviews it."""
    if not deidentified:
        raise HTTPException(422, "confirm that the data are synthetic or de-identified and that you may share them")
    kind, raw = await _read(file, uploads.DATASET_KINDS)
    report, records, labels, _ = uploads.validate_dataset(uploads.table_of(kind, raw), SCHEMA, MAN["model_version"])
    if not report["suitable_for"]["training"]:
        return JSONResponse(status_code=422, content={"detail": "not suitable for training", "report": report})
    try:
        meta = registry.submit_contribution(report, records, labels, source, note)
    except ValueError as e:
        raise HTTPException(429, str(e)) from e
    _event("contribution stored", id=meta["id"], rows=meta["rows"])
    return {"id": meta["id"], "status": meta["status"], "report": report}


@app.get("/api/models", tags=["model information"])
def models():
    reg = registry.registry(BASELINE.manifest)
    return {"deployed": reg["deployed"], "models": list(reg["models"].values())}


@app.get("/api/models/{version}", tags=["model information"])
def model_detail(version: str):
    reg = registry.registry(BASELINE.manifest)
    if version not in reg["models"]:
        raise HTTPException(404, "unknown model version")
    entry = reg["models"][version]
    man = BASELINE.manifest if entry["kind"] == "baseline" else P.load(registry.candidate_dir(version, reg)).manifest
    return {"registry": entry, "manifest": {k: v for k, v in man.items() if k != "training_data"} | {
        "training_data": {k: v for k, v in man.get("training_data", {}).items() if "file" not in k}}}  # fmt: skip


# ------------------------------------------------------------------------------------------------- admin API
@app.get("/api/contributions", dependencies=[Depends(require_admin)], tags=["admin"])
def contributions_list():
    return [{k: v for k, v in m.items() if k != "validation_report"} for m in registry.list_contributions()]


@app.get("/api/contributions/{cid}", dependencies=[Depends(require_admin)], tags=["admin"])
@app.get("/api/datasets/{cid}/validation", dependencies=[Depends(require_admin)], tags=["admin"])
def contribution_detail(cid: str):
    try:
        return registry.get_contribution(cid)
    except KeyError as e:
        raise HTTPException(404, "unknown contribution") from e


class Decision(BaseModel):
    note: str = Field("", max_length=500)


@app.post("/api/contributions/{cid}/{action}", dependencies=[Depends(require_admin)], tags=["admin"])
def contribution_decide(cid: str, action: Literal["approve", "reject"], body: Decision):
    try:
        meta = registry.decide_contribution(cid, action == "approve", body.note)
    except KeyError as e:
        raise HTTPException(404, "unknown contribution") from e
    except ValueError as e:
        raise HTTPException(409, str(e)) from e
    _event("contribution decided", id=cid, status=meta["status"])
    return meta


class TrainRequest(BaseModel):
    contribution: str = Field(..., pattern=r"^[0-9a-f]{12}$")


@app.post("/api/training/jobs", dependencies=[Depends(require_admin)], status_code=202, tags=["admin"])
def training_start(body: TrainRequest):
    try:
        job = registry.start_training(body.contribution, BASELINE.manifest, MODEL)
    except KeyError as e:
        raise HTTPException(404, "unknown contribution") from e
    except ValueError as e:
        raise HTTPException(409, str(e)) from e
    except RuntimeError as e:
        raise HTTPException(409, str(e)) from e
    _event("training started", job=job["id"])
    return job


@app.get("/api/training/jobs", dependencies=[Depends(require_admin)], tags=["admin"])
def training_jobs():
    return registry.list_jobs()


@app.get("/api/training/jobs/{jid}", dependencies=[Depends(require_admin)], tags=["admin"])
def training_job(jid: str):
    try:
        return registry.get_job(jid)
    except KeyError as e:
        raise HTTPException(404, "unknown job") from e


@app.get("/api/experiments", dependencies=[Depends(require_admin)], tags=["admin"])
def experiments():
    return [j for j in registry.list_jobs() if j["status"] == "succeeded"]


@app.post("/api/models/{version}/{action}", dependencies=[Depends(require_admin)], tags=["admin"])
def model_action(version: str, action: Literal["approve", "deploy"], body: Decision):
    global MODEL, MAN
    try:
        new = _load_version(version) if action == "deploy" else None  # verify BEFORE changing the registry
    except KeyError as e:
        raise HTTPException(404, "unknown model version") from e
    except Exception as e:  # hash, allow-list, version or schema check failed: the message may hold server paths
        log.warning("deploy refused: artifact verification failed", extra={"extra_fields": {"version": version}})
        raise HTTPException(409, "the model artifact failed verification and was not deployed") from e
    try:
        entry = registry.set_status(
            version, "approved" if action == "approve" else "deployed", BASELINE.manifest, body.note
        )
    except KeyError as e:
        raise HTTPException(404, "unknown model version") from e
    except ValueError as e:
        raise HTTPException(409, str(e)) from e
    if new is not None:
        MODEL, MAN = new, new.manifest
    _event("model status changed", version=version, status=entry["status"])
    return entry


# ------------------------------------------------------------------------------------------------- website
WEB = Path(__file__).resolve().parents[1] / "web"
if WEB.exists():
    app.mount("/", StaticFiles(directory=WEB, html=True), name="web")
