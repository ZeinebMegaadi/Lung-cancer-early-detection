"""Website platform: upload checks, document extraction, dataset validation, batch scoring, contributions, admin
authorisation and the candidate lifecycle (candidate -> evaluated -> approved -> deployed -> rollback).
Everything uses SYNTHETIC data (scripts/make_demo_files.py) and a synthetic artifact; no NHIS file is needed."""

import io
import json
import logging
import time
import zipfile

import numpy as np
import pandas as pd
import pytest
from conftest import example_record

from lung_cancer_pipeline import data, registry, uploads
from scripts.make_demo_files import PERSON_LINES, make_docx, make_pdf, make_xlsx, synthetic_rows

ADMIN = {"authorization": "Bearer test-admin-token-0123456789"}


def schema(artifact_dir):
    from lung_cancer_pipeline import predict

    return predict.load(artifact_dir).schema


def csv_bytes(df):
    return df.to_csv(index=False).encode()


def as_table(df):
    return uploads.table_of("csv", csv_bytes(df))  # the real upload path (empty cells -> '')


# ------------------------------------------------------------------------------------------------- file checks
@pytest.mark.parametrize(
    "name, raw, msg",
    [
        ("a.exe", b"MZ", "unsupported"),
        ("a.csv", b"", "empty"),
        ("a.pdf", b"not a pdf", "PDF"),
        ("a.xlsx", b"not a zip", "valid .xlsx"),
        ("a.docx", b"PK\x03\x04garbage", "valid .docx"),
        ("a.txt", b"abc\x00def", "binary"),
        ("a.csv", "é".encode("latin-1"), "UTF-8"),
    ],
)
def test_sniff_rejects_bad_files(name, raw, msg):
    with pytest.raises(uploads.UploadError, match=msg):
        uploads.sniff(name, raw, uploads.DATASET_KINDS | uploads.DOCUMENT_KINDS)


def test_sniff_rejects_oversized_and_zip_bombs():
    with pytest.raises(uploads.UploadError, match="larger than"):
        uploads.sniff("a.txt", b"x" * (uploads.MAX_BYTES + 1), uploads.DOCUMENT_KINDS)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("word/document.xml", "<a/>")
        z.writestr("pad.bin", b"\0" * (uploads.MAX_UNZIPPED + 1))  # compresses to a few kB
    assert len(buf.getvalue()) < uploads.MAX_BYTES
    with pytest.raises(uploads.UploadError, match="expands"):
        uploads.sniff("a.docx", buf.getvalue(), uploads.DOCUMENT_KINDS)


def test_extension_must_match_content():
    with pytest.raises(uploads.UploadError):
        uploads.sniff("data.xlsx", b"age,sex\n1,2\n", uploads.DATASET_KINDS)


# ------------------------------------------------------------------------------------------------- documents
@pytest.mark.parametrize("kind, build", [("txt", lambda: ("\n".join(PERSON_LINES)).encode()), ("pdf", lambda: make_pdf(PERSON_LINES)), ("docx", lambda: make_docx(PERSON_LINES))])  # fmt: skip
def test_document_extraction_statuses(kind, build, artifact_dir):
    raw = build()
    text = uploads.text_of(uploads.sniff(f"p.{kind}", raw, uploads.DOCUMENT_KINDS), raw)
    r = uploads.extract_fields(text, schema(artifact_dir))
    f = r["fields"]
    assert f["race_ethnicity"] == {"value": "White", "status": "explicit", "source_label": "Race/ethnicity", "note": ""}
    assert f["sex"]["value"] == "Female" and f["sex"]["status"] == "inferred"  # 'F' is a synonym: must be confirmed
    assert f["diabetes"]["value"] == "No" and f["diabetes"]["status"] == "explicit"
    assert f["income_group"]["status"] == "ambiguous" and f["income_group"]["value"] is None  # '$52,000' not mappable
    assert not r["complete"]
    assert {u["label"] for u in r["unused_labels"]} == {"COPD", "Pack-years"}  # reported, never silently dropped


def test_document_conflicts_missing_and_invalid(artifact_dir):
    sc = schema(artifact_dir)
    r = uploads.extract_fields("Age: 12\nSmoking: Never\nSmoking status: Current\nNotes: nothing here", sc)
    assert r["fields"]["age"]["status"] == "invalid" and r["fields"]["age"]["value"] is None
    assert r["fields"]["smoking_status"]["status"] == "ambiguous"
    assert r["fields"]["asthma"]["status"] == "missing"
    assert r["fields"]["sex"]["status"] == "missing"
    r = uploads.extract_fields("Age: 90", sc)
    assert r["fields"]["age"]["value"] == 85 and r["fields"]["age"]["status"] == "inferred"


def test_pdf_without_text_is_refused():
    with pytest.raises(uploads.UploadError, match="no extractable text"):
        uploads.text_of("pdf", make_pdf([]))
    with pytest.raises(uploads.UploadError, match="could not be read"):
        uploads.text_of("pdf", b"%PDF-1.4\ngarbage")


def test_malformed_docx_is_a_400_not_a_500(api_client):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as z:
        z.writestr("word/document.xml", "<w:document><unclosed>")
    r = api_client.post("/api/documents/extract", files={"file": ("p.docx", buf.getvalue(), "text/plain")})
    assert r.status_code == 400 and "could not be read" in r.json()["detail"]


def test_interrupted_job_is_marked_failed_at_startup(api_client):
    stale = {
        "id": "abcdef123456",
        "contribution": "x",
        "snapshot": "x",
        "status": "running",
        "created_utc": "t",
        "log": [],
    }
    path = registry.STATE / "jobs" / "abcdef123456.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(stale))
    assert registry.recover_interrupted_jobs() == ["abcdef123456"]
    job = api_client.get("/api/training/jobs/abcdef123456", headers=ADMIN).json()
    assert job["status"] == "failed" and "interrupted" in job["error"]
    path.unlink()


def test_tampered_snapshot_is_never_trained(api_client):
    files = {"file": ("t.csv", csv_bytes(synthetic_rows(6000, seed=13)), "text/csv")}
    cid = api_client.post(
        "/api/contributions", data={"source": "synthetic", "deidentified": "true"}, files=files
    ).json()["id"]
    snap = api_client.post(f"/api/contributions/{cid}/approve", json={}, headers=ADMIN).json()["snapshot"]
    path = registry.STATE / "snapshots" / snap / "data.csv"
    path.chmod(0o644)
    path.write_text(path.read_text().replace(",0\n", ",1\n", 1))  # flip one label
    job = api_client.post("/api/training/jobs", json={"contribution": cid}, headers=ADMIN).json()
    for _ in range(200):
        job = api_client.get(f"/api/training/jobs/{job['id']}", headers=ADMIN).json()
        if job["status"] != "running":
            break
        time.sleep(0.1)
    assert job["status"] == "failed" and "integrity" in job["error"]
    assert all(
        m["kind"] == "baseline" or m.get("snapshot_sha256") != snap
        for m in api_client.get("/api/models").json()["models"]
    )


# ------------------------------------------------------------------------------------------------- datasets
def test_dataset_validation_reports_every_excluded_row(artifact_dir):
    d = synthetic_rows(200, seed=3)
    d.loc[5, "sex"] = "Other"
    d.loc[6, "income_group"] = ""
    d.loc[7, "age"] = 15
    d["CANEV_A"] = 1  # outcome-derived: must be ignored
    for kind, raw in (("csv", csv_bytes(d)), ("xlsx", make_xlsx(d))):
        table = uploads.table_of(uploads.sniff(f"d.{kind}", raw, uploads.DATASET_KINDS), raw)
        rep, recs, y, lines = uploads.validate_dataset(table, schema(artifact_dir), "v")
        assert rep["rows"] == 200 and rep["usable_rows"] == 197 and rep["excluded_rows"] == 3
        assert rep["excluded_by_problem"] == {"sex": 1, "income_group": 1, "age": 1}
        assert [e["row"] for e in rep["row_errors_first_200"]] == [7, 8, 9]  # file lines (header = 1)
        assert 7 not in lines and len(lines) == 197
        assert rep["columns"]["identifier_like_ignored"] == ["person_id"]
        assert rep["columns"]["outcome_derived_ignored"] == ["CANEV_A"]
        assert all(set(r) == set(schema(artifact_dir)["fields"]) for r in recs)  # no id, no outcome in records
        assert rep["target"]["positives"] + rep["target"]["negatives"] == 197 and len(y) == 197


def test_dataset_missing_columns_and_training_suitability(artifact_dir):
    sc = schema(artifact_dir)
    rep, recs, *_ = uploads.validate_dataset(as_table(synthetic_rows(50).drop(columns=["asthma"])), sc, "v")
    assert rep["columns"]["missing"] == ["asthma"] and rep["usable_rows"] == 0 and not rep["suitable_for"]["inference"]
    unlabelled = as_table(synthetic_rows(100, labelled=False))
    rep, *_ = uploads.validate_dataset(unlabelled, sc, "v")
    assert rep["suitable_for"] == {"inference": True, "training": False}
    small = as_table(synthetic_rows(300, seed=4))
    rep, *_ = uploads.validate_dataset(small, sc, "v")
    assert not rep["suitable_for"]["training"] and any("at least" in r for r in rep["reasons"])
    big = as_table(synthetic_rows(6000, seed=12))
    rep, *_ = uploads.validate_dataset(big, sc, "v")
    assert rep["suitable_for"]["training"] and rep["target"]["severe_imbalance"]
    big.loc[1, "person_id"] = big.loc[0, "person_id"]
    big.loc[2, "lung_cancer"] = "maybe"
    rep, *_ = uploads.validate_dataset(big, sc, "v")
    assert not rep["suitable_for"]["training"] and rep["duplicate_identifiers"] == 1
    assert rep["target"]["invalid_or_missing_labels"] == 1


# ------------------------------------------------------------------------------------------------- API
def test_public_endpoints(api_client):
    s = api_client.get("/api/schema").json()
    assert s["fields"][0] == "age" and set(s["help"]) == set(s["fields"])
    p = api_client.get("/api/project").json()
    assert p["cohort"]["train"] == {"adults": 111565, "cases": 459} and "early detection" in p["target"]["is_not"]
    assert any("age bands" in x for x in p["limitations_post_freeze"])  # known after the freeze, shown on the site
    info = api_client.get("/api/model/info").json()
    assert info["model_version"] == api_client.get("/health").json()["model_version"]
    m = api_client.get("/api/model/metrics").json()
    assert "external" in m["provenance"]
    assert api_client.get("/api/figures/../../etc/passwd").status_code == 404
    assert api_client.get("/api/docs/../README").status_code == 404
    page = api_client.get("/")
    assert page.status_code == 200 and "research prototype" in page.text
    assert page.headers["cache-control"] == "no-cache"  # an updated app.js is never served stale
    assert "cache-control" not in api_client.get("/api/schema").headers


def test_predict_with_explanation_adds_up(api_client):
    r = api_client.post("/api/predict", json=example_record()).json()
    ex = r["explanation"]
    logit = ex["intercept"] + sum(c["log_odds"] for c in ex["contributions"])
    assert 1 / (1 + np.exp(-logit)) == pytest.approx(r["probability"], rel=1e-9)
    assert {c["field"] for c in ex["contributions"]} == set(example_record())
    assert api_client.post("/api/predict", json=example_record(sex="Other")).status_code == 422


def test_document_endpoint_never_scores(api_client):
    r = api_client.post("/api/documents/extract", files={"file": ("p.pdf", make_pdf(PERSON_LINES), "application/pdf")})
    assert r.status_code == 200
    body = r.json()
    assert "probability" not in json.dumps(body) and body["fields"]["age"]["value"] == 67
    r = api_client.post("/api/documents/extract", files={"file": ("p.csv", b"a,b\n1,2\n", "text/csv")})
    assert r.status_code == 400 and "unsupported" in r.json()["detail"]


def test_batch_prediction_maps_rows(api_client):
    d = synthetic_rows(120, seed=5, labelled=False)
    d.loc[0, "sex"] = "Other"
    r = api_client.post("/api/predict/batch", files={"file": ("b.csv", csv_bytes(d), "text/csv")})
    assert r.status_code == 200
    b = r.json()
    assert b["report"]["excluded_rows"] == 1 and len(b["predictions"]) == 119
    assert b["predictions"][0]["row"] == 3  # line 2 (first data row) was invalid
    assert "person_id" not in json.dumps(b["predictions"])
    bad = d.copy()
    bad["sex"] = "Other"
    r = api_client.post("/api/predict/batch", files={"file": ("b.csv", csv_bytes(bad), "text/csv")})
    assert r.status_code == 422 and r.json()["report"]["usable_rows"] == 0


def test_request_size_limit(api_client):
    big = b"x" * (uploads.MAX_BYTES + 200 * 1024)
    r = api_client.post("/api/datasets/validate", files={"file": ("b.csv", big, "text/csv")})
    assert r.status_code == 413


def test_admin_endpoints_require_token(api_client):
    for method, path in [("get", "/api/contributions"), ("get", "/api/training/jobs"), ("post", "/api/training/jobs"),
                         ("post", "/api/models/x/approve"), ("post", "/api/models/x/deploy")]:  # fmt: skip
        assert api_client.request(method, path, json={}).status_code == 401
        assert api_client.request(method, path, json={}, headers={"authorization": "Bearer wrong"}).status_code == 401


def test_uploaded_content_is_not_logged(api_client):
    import api.main as M

    buf = io.StringIO()
    h = logging.StreamHandler(buf)
    h.setFormatter(M.JsonFormatter())
    M.log.addHandler(h)
    try:
        api_client.post(
            "/api/documents/extract", files={"file": ("p.txt", b"Age: 63.123\nSex: SENTINEL_VALUE\n", "text/plain")}
        )
        api_client.post("/api/documents/extract", files={"file": ("p.pdf", b"%PDF-SENTINEL_PDF", "application/pdf")})
    finally:
        M.log.removeHandler(h)
    out = buf.getvalue()
    assert "document extracted" in out and "SENTINEL" not in out and "63.123" not in out


def test_full_lifecycle_never_touches_the_baseline(api_client, artifact_dir):
    """contribute -> approve (snapshot) -> train -> evaluated -> deploy refused -> approve -> deploy -> rollback."""
    base_hash = data.file_sha256(artifact_dir / "lr_reduced.skops")
    base_version = api_client.get("/health").json()["model_version"]
    train = synthetic_rows(6000, seed=12)
    form = {"source": "synthetic test data", "note": "", "deidentified": "false"}
    files = {"file": ("t.csv", csv_bytes(train), "text/csv")}
    assert api_client.post("/api/contributions", data=form, files=files).status_code == 422  # consent required
    small = {"file": ("t.csv", csv_bytes(synthetic_rows(100)), "text/csv")}
    assert api_client.post("/api/contributions", data=form | {"deidentified": "true"}, files=small).status_code == 422
    r = api_client.post("/api/contributions", data=form | {"deidentified": "true"}, files=files)
    assert r.status_code == 200 and r.json()["status"] == "pending"
    cid = r.json()["id"]
    stored = pd.read_csv(registry.STATE / "contributions" / cid / "data.csv")
    assert "person_id" not in stored and len(stored) == 6000  # identifiers are not stored

    # an unapproved dataset cannot be trained on
    assert api_client.post("/api/training/jobs", json={"contribution": cid}, headers=ADMIN).status_code == 409
    meta = api_client.post(f"/api/contributions/{cid}/approve", json={"note": "ok"}, headers=ADMIN).json()
    snap = registry.STATE / "snapshots" / meta["snapshot"] / "data.csv"
    assert snap.exists() and data.file_sha256(snap) == meta["snapshot"]
    assert api_client.post(f"/api/contributions/{cid}/approve", json={}, headers=ADMIN).status_code == 409

    # concurrency: no second job while one holds the lock
    assert registry._training.acquire(blocking=False)
    try:
        assert api_client.post("/api/training/jobs", json={"contribution": cid}, headers=ADMIN).status_code == 409
    finally:
        registry._training.release()
    job = api_client.post("/api/training/jobs", json={"contribution": cid}, headers=ADMIN).json()
    for _ in range(300):
        job = api_client.get(f"/api/training/jobs/{job['id']}", headers=ADMIN).json()
        if job["status"] != "running":
            break
        time.sleep(0.2)
    assert job["status"] == "succeeded", job
    version = job["model_version"]
    rep = job["report"]
    assert 0 <= rep["candidate_on_snapshot_test"]["ap"] <= 1 and rep["test_cases"] > 0
    assert rep["deployed_on_snapshot_test"]["model_version"] == base_version

    # the candidate is NOT served until it is approved and deployed
    assert api_client.get("/health").json()["model_version"] == base_version
    assert api_client.post(f"/api/models/{version}/deploy", json={}, headers=ADMIN).status_code == 409
    assert (
        api_client.post(f"/api/models/{version}/approve", json={"note": "ok"}, headers=ADMIN).json()["status"]
        == "approved"
    )
    try:
        assert api_client.post(f"/api/models/{version}/deploy", json={}, headers=ADMIN).json()["status"] == "deployed"
        assert api_client.get("/health").json()["model_version"] == version
        assert api_client.post("/predict", json=example_record()).json()["model_version"] == version
        reg = api_client.get("/api/models").json()
        assert reg["deployed"] == version and {m["status"] for m in reg["models"]} >= {"approved", "deployed"}
    finally:  # rollback to the baseline (always allowed)
        r = api_client.post(f"/api/models/{base_version}/deploy", json={"note": "rollback"}, headers=ADMIN)
        assert r.status_code == 200
    assert api_client.get("/health").json()["model_version"] == base_version
    assert data.file_sha256(artifact_dir / "lr_reduced.skops") == base_hash  # baseline artifact untouched
    detail = api_client.get(f"/api/models/{version}").json()
    assert detail["manifest"]["training_data"]["snapshot_sha256"] == meta["snapshot"]
    hist = [h["status"] for h in detail["registry"]["history"]]
    assert hist == ["candidate", "evaluated", "approved", "deployed", "approved"]
    lo, hi = rep["candidate_on_snapshot_test"]["ap_minus_deployed_ci95"]
    assert lo <= rep["candidate_on_snapshot_test"]["ap"] - rep["deployed_on_snapshot_test"]["ap"] <= hi

    # a damaged candidate artifact is refused at deployment, without exposing server paths, and nothing changes
    art = registry.STATE / "candidates" / detail["registry"]["location"] / "lr_reduced.skops"
    art.write_bytes(art.read_bytes()[:-10])
    r = api_client.post(f"/api/models/{version}/deploy", json={}, headers=ADMIN)
    assert (
        r.status_code == 409 and "verification" in r.text and str(registry.STATE) not in r.text and ":\\" not in r.text
    )
    assert api_client.get("/health").json()["model_version"] == base_version
