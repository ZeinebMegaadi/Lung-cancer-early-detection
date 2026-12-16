"""API contract checks added for the developer handoff (synthetic artifact; see docs/API_REFERENCE.md)."""

import json

from conftest import example_record
from fastapi.testclient import TestClient

from scripts.make_demo_files import synthetic_rows


def test_inference_is_deterministic_and_batch_equals_single(api_client):
    a = api_client.post("/predict", json=example_record()).json()
    b = api_client.post("/predict", json=example_record()).json()
    assert a == b
    rows = synthetic_rows(5, seed=11, labelled=False)
    one = rows.iloc[[0]]
    batch = api_client.post(
        "/api/predict/batch", files={"file": ("b.csv", one.to_csv(index=False).encode(), "text/csv")}
    )
    rec = {k: v for k, v in one.iloc[0].items() if k in example_record()}
    rec["age"] = None if rec["age"] in ("", None) else float(rec["age"])
    single = api_client.post("/api/predict", json=rec).json()
    assert batch.json()["predictions"][0]["probability"] == single["probability"]


def test_every_score_carries_the_research_only_contract(api_client):
    for body in (
        api_client.post("/predict", json=example_record()).json(),
        api_client.post("/api/predict", json=example_record()).json(),
    ):
        assert body["research_only"] is True and body["limitations"] and "not a diagnosis" in body["disclaimer"]
        assert body["model_name"] and body["model_version"]
    d = synthetic_rows(20, seed=3, labelled=True)
    d.insert(0, "patient_id", [f"P{i}" for i in range(len(d))])
    d["CANEV_A"] = "1"
    r = api_client.post("/api/predict/batch", files={"file": ("b.csv", d.to_csv(index=False).encode(), "text/csv")})
    out = r.json()
    assert r.status_code == 200 and out["research_only"] is True and out["limitations"]
    assert "patient_id" in out["report"]["columns"]["identifier_like_ignored"]
    assert "CANEV_A" in out["report"]["columns"]["outcome_derived_ignored"]
    assert "P0" not in json.dumps(out["predictions"])  # identifiers are never echoed back


def test_admin_disabled_without_a_configured_token(api_client, monkeypatch):
    import api.main as M

    monkeypatch.setattr(M, "ADMIN_TOKEN", "")
    r = api_client.get("/api/contributions", headers={"authorization": "Bearer "})
    assert r.status_code == 503
    monkeypatch.setattr(M, "ADMIN_TOKEN", "short")  # < 16 characters counts as not configured
    assert api_client.get("/api/contributions", headers={"authorization": "Bearer short"}).status_code == 503


def test_upload_without_content_length_is_refused(api_client):
    def body():
        yield b'--x\r\nContent-Disposition: form-data; name="file"; filename="a.csv"\r\n\r\nage\r\n--x--\r\n'

    r = api_client.post(
        "/api/datasets/validate", content=body(), headers={"content-type": "multipart/form-data; boundary=x"}
    )
    assert r.status_code == 411


def test_unexpected_error_has_the_json_error_shape(api_client, monkeypatch):
    import api.main as M

    monkeypatch.setattr(M, "_explain", lambda *a: 1 / 0)
    r = TestClient(M.app, raise_server_exceptions=False).post("/api/predict", json=example_record())
    assert r.status_code == 500 and r.json() == {"detail": "internal error"}


def test_no_cross_origin_access_by_default(api_client):
    r = api_client.get("/health", headers={"origin": "https://example.org"})
    assert "access-control-allow-origin" not in r.headers


def test_openapi_groups_routes_and_documents_the_response(api_client):
    spec = api_client.get("/openapi.json").json()
    tags = {t for p in spec["paths"].values() for op in p.values() for t in op.get("tags", [])}
    assert {"prediction", "admin", "model information", "documents and datasets"} <= tags
    props = spec["components"]["schemas"]["PredictResponse"]["properties"]
    assert {"research_only", "limitations", "model_name", "threshold", "above_threshold"} <= set(props)
