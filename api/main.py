"""FastAPI research inference service.

    uvicorn api.main:app --port 8000          (MODEL_DIR = folder holding lr_reduced.skops + lr_reduced.json)

GET  /health    service and artifact identity (model version, SHA-256, threshold)
POST /predict   one record -> probability + flag at the documented threshold (research output, not a diagnosis)
Docs: /docs (Swagger UI), /openapi.json.

The request schema is generated from the artifact manifest; validation and scoring are lung_cancer_pipeline.predict,
the same code the CLI and the Streamlit app use.
"""
import json
import logging
import sys
import time
from typing import Literal, Optional

from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from pydantic import BaseModel, ConfigDict, Field, create_model

from lung_cancer_pipeline import __version__
from lung_cancer_pipeline import predict as P


class JsonFormatter(logging.Formatter):
    def format(self, r):
        return json.dumps({"ts": self.formatTime(r, "%Y-%m-%dT%H:%M:%S"), "level": r.levelname, "logger": r.name,
                           "event": r.getMessage(), **getattr(r, "extra_fields", {})})


handler = logging.StreamHandler(sys.stdout)
handler.setFormatter(JsonFormatter())
log = logging.getLogger("lcp.api")
log.handlers, log.propagate = [handler], False
log.setLevel(logging.INFO)

MODEL = P.load()          # verified (SHA-256 + skops allow-list) at start-up: the service does not start without it
SCHEMA, MAN = MODEL.schema, MODEL.manifest
LO, HI = SCHEMA["age_range"]
log.info("model loaded", extra={"extra_fields": {"model_version": MAN["model_version"],
                                                 "artifact_sha256": MAN["artifact_sha256"]}})

_fields = {"age": (Optional[float], Field(..., ge=LO, le=HI, description=f"age at interview, {LO}-{HI} "
                                          f"({HI} = {HI} or older); null if unknown", examples=[62]))}
for f, allowed in SCHEMA["categories"].items():
    _fields[f] = (Literal[tuple(allowed)], Field(..., examples=[allowed[0]]))
PredictRequest = create_model("PredictRequest", __config__=ConfigDict(extra="forbid", strict=True), **_fields)


class PredictResponse(BaseModel):
    model_version: str
    probability: float = Field(ge=0, le=1)
    operating_point: str
    threshold: float
    above_threshold: bool
    training_prevalence: float
    ratio_to_training_prevalence: float
    interpretation: str
    disclaimer: str


app = FastAPI(title="Lung-cancer history research model", version=__version__,
              description="Cross-sectional research model (NHIS 2019-2023): estimated probability that an adult with "
                          "these survey answers REPORTS a lifetime lung-cancer history. Not a diagnostic, screening "
                          "or early-detection tool; not a prediction of future cancer.")


@app.middleware("http")
async def access_log(request: Request, call_next):
    t = time.perf_counter()
    response = await call_next(request)
    log.info("request", extra={"extra_fields": {"method": request.method, "path": request.url.path,
                                                "status": response.status_code,
                                                "ms": round(1000 * (time.perf_counter() - t), 1)}})
    return response


@app.exception_handler(RequestValidationError)
async def invalid_request(request: Request, exc: RequestValidationError):
    errors = [{"field": ".".join(str(x) for x in e["loc"][1:]) or "body", "problem": e["msg"]} for e in exc.errors()]
    log.info("rejected input", extra={"extra_fields": {"errors": errors}})
    return JSONResponse(status_code=422, content={"detail": "invalid input", "errors": errors})


@app.get("/health")
def health():
    return {"status": "ok", "model_version": MAN["model_version"], "artifact_sha256": MAN["artifact_sha256"],
            "feature_set": MAN["feature_set"]["name"], "operating_point": MAN["operating_point"],
            "threshold": MAN["thresholds"][MAN["operating_point"]], "training_rows": MAN["training_data"]["rows"],
            "package_version": __version__}


@app.post("/predict", response_model=PredictResponse)
def predict(req: PredictRequest):
    try:
        return P.predict(MODEL, [req.model_dump()])[0]
    except ValueError as e:              # second, identical check in the shared validator
        return JSONResponse(status_code=422, content={"detail": "invalid input", "errors": [{"problem": str(e)}]})
