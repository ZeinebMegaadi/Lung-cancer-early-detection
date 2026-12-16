"""FastAPI service (TestClient on a synthetic-data artifact) and, optionally, the running Docker container."""

import json
import os
import urllib.error
import urllib.request

import pytest
from conftest import example_record, requires_artifact

from lung_cancer_pipeline import config as C
from lung_cancer_pipeline import predict

FIELDS = {
    "model_version",
    "probability",
    "operating_point",
    "threshold",
    "above_threshold",
    "training_prevalence",
    "ratio_to_training_prevalence",
    "interpretation",
    "disclaimer",
    "model_name",
    "research_only",
    "limitations",
}


def test_health(api_client, artifact_dir):
    r = api_client.get("/health")
    assert r.status_code == 200
    man = json.loads((artifact_dir / "lr_reduced.json").read_text())
    assert r.json()["status"] == "ok" and r.json()["artifact_sha256"] == man["artifact_sha256"]


def test_valid_prediction_matches_shared_pipeline(api_client, artifact_dir):
    r = api_client.post("/predict", json=example_record())
    assert r.status_code == 200
    body = r.json()
    assert set(body) == FIELDS
    assert 0 <= body["probability"] <= 1 and body["above_threshold"] == (body["probability"] >= body["threshold"])
    local = predict.predict(predict.load(artifact_dir), [example_record()])[0]
    assert body["probability"] == pytest.approx(local["probability"], abs=1e-12)
    assert "not a diagnosis" in body["disclaimer"]
    assert body["research_only"] is True and body["model_name"] == "lr_reduced"
    assert any("does not rule out" in x for x in body["limitations"])


def test_unknown_answers_accepted(api_client):
    r = api_client.post("/predict", json=example_record(age=None, education="Unknown", smoking_status="Unknown"))
    assert r.status_code == 200


@pytest.mark.parametrize(
    "bad, field",
    [
        ({"sex": "Other"}, "sex"),
        ({"age": 17}, "age"),
        ({"age": 86}, "age"),
        ({"age": "62"}, "age"),
        ({"age": True}, "age"),
        ({"smoking_status": "Yes"}, "smoking_status"),
        ({"diabetes": None}, "diabetes"),
    ],
)
def test_invalid_values_rejected(api_client, bad, field):
    r = api_client.post("/predict", json=example_record(**bad))
    assert r.status_code == 422
    assert any(e["field"].startswith(field) for e in r.json()["errors"])


def test_missing_and_extra_fields_rejected(api_client):
    rec = example_record()
    del rec["asthma"]
    r = api_client.post("/predict", json=rec)
    assert r.status_code == 422 and any(e["field"] == "asthma" for e in r.json()["errors"])
    r = api_client.post("/predict", json=example_record(copd="Yes"))  # not an input of the primary model
    assert r.status_code == 422 and any(e["field"] == "copd" for e in r.json()["errors"])
    assert (
        api_client.post("/predict", content="not json", headers={"content-type": "application/json"}).status_code == 422
    )


def test_openapi_documents_the_schema(api_client):
    spec = api_client.get("/openapi.json").json()
    props = spec["components"]["schemas"]["PredictRequest"]["properties"]
    assert set(props) == set(example_record())


# ---------------------------------------------------------------- the real artifact and the running container
@requires_artifact
def test_real_artifact_scores_examples():
    m = predict.load(C.MODELS)
    out = predict.predict(m, [example_record(), example_record(age=None, smoking_status="Never")])
    assert all(0 <= o["probability"] <= 1 for o in out)
    assert m.manifest["feature_set"]["name"] == "reduced" and m.manifest["role"] == "primary"


URL = os.environ.get("LCP_API_URL")


@pytest.mark.docker
@pytest.mark.skipif(not URL, reason="set LCP_API_URL (e.g. http://localhost:8000) to test the running container")
def test_container_uses_the_same_artifact_and_pipeline():
    def call(path, payload=None):
        req = urllib.request.Request(
            URL + path,
            data=None if payload is None else json.dumps(payload).encode(),
            headers={"content-type": "application/json"},
        )
        try:
            with urllib.request.urlopen(req, timeout=10) as r:
                return r.status, json.loads(r.read())
        except urllib.error.HTTPError as e:
            return e.code, json.loads(e.read())

    m = predict.load(C.MODELS)
    status, health = call("/health")
    assert status == 200 and health["artifact_sha256"] == m.manifest["artifact_sha256"]
    recs = [
        example_record(),
        example_record(age=None, smoking_status="Unknown", education="Unknown"),
        example_record(age=80, smoking_status="Current", heart_disease="Yes"),
    ]
    for rec, local in zip(recs, predict.predict(m, recs), strict=True):
        status, body = call("/predict", rec)
        assert status == 200 and body["probability"] == pytest.approx(local["probability"], abs=1e-12)
    assert call("/predict", example_record(sex="Other"))[0] == 422
    assert call("/predict", {k: v for k, v in example_record().items() if k != "age"})[0] == 422


def test_logs_never_contain_submitted_answers(api_client):
    import io
    import logging

    import api.main as M

    buf = io.StringIO()
    h = logging.StreamHandler(buf)
    h.setFormatter(M.JsonFormatter())
    M.log.addHandler(h)
    try:
        api_client.post("/predict", json=example_record(sex="SENTINEL_SEX", age=61.5))  # rejected
        api_client.post("/predict", json=example_record(age=63.25))  # accepted
    finally:
        M.log.removeHandler(h)
    out = buf.getvalue()
    assert '"status": 422' in out and '"status": 200' in out
    assert "SENTINEL_SEX" not in out and "61.5" not in out and "63.25" not in out


def test_internal_error_is_generic(api_client, monkeypatch):
    from fastapi.testclient import TestClient

    import api.main as M

    def boom(*a, **k):
        raise RuntimeError("secret detail C:/internal/path")

    monkeypatch.setattr(M.P, "predict", boom)
    r = TestClient(M.app, raise_server_exceptions=False).post("/predict", json=example_record())
    assert r.status_code == 500 and "secret" not in r.text and "internal/path" not in r.text
