"""Inference: the single path used by the CLI, the FastAPI service and the Streamlit app.

    model = load()                         # verified artifact + manifest (models/final_v1/lr_reduced.*)
    predict(model, [record, ...])          # validate -> the artifact's own pipeline -> probability + flag

The input schema is the one stored in the artifact's manifest at training time; nothing is re-encoded here.
"""

import math
import os
from dataclasses import dataclass

import pandas as pd

from . import artifacts
from . import config as C


@dataclass
class Model:
    pipe: object
    manifest: dict

    @property
    def schema(self):
        return self.manifest["input_schema"]


def load(model_dir=None, name="lr_reduced"):
    pipe, manifest = artifacts.load(model_dir or os.environ.get("MODEL_DIR", C.MODELS), name)
    return Model(pipe, manifest)


def validate(rec, schema):
    """Return the record if valid; raise ValueError listing every problem. Every field is required; missing answers
    are given explicitly ('Unknown' for categorical fields, null for age)."""
    if not isinstance(rec, dict):
        raise ValueError("each record must be a JSON object")
    fields = schema["fields"]
    errors = [f"missing field '{f}'" for f in fields if f not in rec]
    errors += [f"unexpected field '{f}'" for f in rec if f not in fields]
    lo, hi = schema["age_range"]
    age = rec.get("age")
    if (
        "age" in rec
        and age is not None
        and (
            isinstance(age, bool) or not isinstance(age, (int, float)) or not math.isfinite(age) or not lo <= age <= hi
        )
    ):
        errors.append(f"age must be a number from {lo} to {hi} ({hi} = {hi} or older) or null if unknown; got {age!r}")
    for f, allowed in schema["categories"].items():
        if f in rec and rec[f] not in allowed:
            errors.append(f"{f} must be one of {allowed}; got {rec[f]!r}")
    if errors:
        raise ValueError("; ".join(errors))
    return rec


def predict(model, records):
    """Validated records -> list of result dicts (same order)."""
    recs = [validate(r, model.schema) for r in records]
    X = pd.DataFrame(recs, columns=model.schema["fields"])
    X["age"] = pd.to_numeric(X["age"], errors="coerce").astype(float)
    p = model.pipe.predict_proba(X)[:, 1]
    m = model.manifest
    op, t = m["operating_point"], m["thresholds"][m["operating_point"]]
    prev = m["training_data"]["prevalence"]
    return [
        {
            "model_version": m["model_version"],
            "probability": float(pi),
            "operating_point": op,
            "threshold": t,
            "above_threshold": bool(pi >= t),
            "training_prevalence": prev,
            "ratio_to_training_prevalence": float(pi / prev),
            "interpretation": (
                "Above the research threshold (chosen to flag about 60% of reported lung-cancer "
                "histories in training data)"
                if pi >= t
                else "Below the research threshold"
            )
            + "; this is not a diagnosis or a future-risk estimate.",
            "disclaimer": C.DISCLAIMER,
        }
        for pi in p
    ]
