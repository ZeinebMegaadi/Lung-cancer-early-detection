"""Smoke-test the running container against the local pipeline and record the evidence.

    docker compose up -d --build
    python scripts/docker_smoke.py [URL] [--out FILE]     # default URL http://localhost:8000
-> results/docker_smoke/docker_smoke.json by default (exit code 1 if any check fails)

The file results/final_v1/verification/docker_smoke.json is frozen evidence of the 2026-12-04 run: this script never
writes into results/final_v1/ (it refuses an --out path there).
"""

import json
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

from lung_cancer_pipeline import config as C
from lung_cancer_pipeline import predict

_args = sys.argv[1:]
OUT = C.ROOT / "results" / "docker_smoke" / "docker_smoke.json"
if "--out" in _args:
    i = _args.index("--out")
    OUT = C.ROOT / Path(_args[i + 1])  # absolute paths stay absolute
    del _args[i : i + 2]
if (C.ROOT / "results" / "final_v1").resolve() in OUT.resolve().parents:
    sys.exit("refusing to write into results/final_v1/ (frozen evidence); choose another --out")
URL = _args[0] if _args else "http://localhost:8000"
BASE = {
    "age": 62,
    "sex": "Female",
    "race_ethnicity": "White",
    "education": "Some college",
    "income_group": "Middle",
    "smoking_status": "Former",
    "ever_ecigarette": "No",
    "asthma": "No",
    "hypertension": "Yes",
    "heart_disease": "No",
    "diabetes": "No",
}


def call(path, payload=None, raw=None):
    data = raw if raw is not None else (None if payload is None else json.dumps(payload).encode())
    req = urllib.request.Request(URL + path, data=data, headers={"content-type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=10) as r:
            return r.status, json.loads(r.read())
    except urllib.error.HTTPError as e:
        return e.code, json.loads(e.read())


for _ in range(60):  # wait for start-up
    try:
        if call("/health")[0] == 200:
            break
    except OSError:
        time.sleep(1)
checks = {}
m = predict.load(C.MODELS)
status, health = call("/health")
checks["health_200"] = status == 200
checks["same_artifact_sha256"] = health.get("artifact_sha256") == m.manifest["artifact_sha256"]
valid = [
    BASE,
    BASE | {"age": None, "education": "Unknown", "smoking_status": "Unknown"},
    BASE | {"age": 80, "smoking_status": "Current", "heart_disease": "Yes", "income_group": "Below poverty"},
    BASE | {"age": 25, "smoking_status": "Never", "sex": "Male"},
]
local = predict.predict(m, valid)
diffs, probs = [], []
for rec, loc in zip(valid, local, strict=True):
    s, body = call("/predict", rec)
    checks.setdefault("valid_requests_200", True)
    checks["valid_requests_200"] &= s == 200
    probs.append(body.get("probability"))
    diffs.append(abs(body.get("probability", -1) - loc["probability"]))
checks["probabilities_in_0_1"] = all(p is not None and 0 <= p <= 1 for p in probs)
checks["container_equals_local_pipeline"] = max(diffs) < 1e-12
invalid = {
    "unknown_category": BASE | {"sex": "Other"},
    "age_out_of_range": BASE | {"age": 120},
    "age_as_text": BASE | {"age": "62"},
    "missing_field": {k: v for k, v in BASE.items() if k != "diabetes"},
    "extra_field": BASE | {"copd": "Yes"},
}
for name, rec in invalid.items():
    checks[f"rejects_{name}_422"] = call("/predict", rec)[0] == 422
checks["rejects_malformed_json_422"] = call("/predict", raw=b"{not json")[0] == 422

ps = subprocess.run(["docker", "compose", "ps", "--format", "json"], capture_output=True, text=True).stdout
img = subprocess.run(
    [
        "docker",
        "image",
        "inspect",
        "lung-cancer-research-api:1.1.0",
        "--format",
        "{{.Id}} {{.Size}}",
    ],  # = docker-compose.yml
    capture_output=True,
    text=True,
).stdout.split()
logs = (
    subprocess.run(
        ["docker", "compose", "logs", "--no-log-prefix", "--tail", "5", "api"], capture_output=True, text=True
    )
    .stdout.strip()
    .splitlines()
)
out = {
    "url": URL,
    "all_passed": all(checks.values()),
    "checks_passed": sum(checks.values()),
    "checks": len(checks),
    "model_version": health.get("model_version"),
    "artifact_sha256": health.get("artifact_sha256"),
    "max_abs_probability_difference": max(diffs),
    "example_probabilities": probs,
    "image_id": img[0][:19] if img else None,
    "image_size_mb": round(int(img[1]) / 2**20) if len(img) > 1 else None,
    "compose_ps": ps.strip()[:400],
    "log_sample": logs,
    "detail": checks,
    "checked_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
}
OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(out, indent=2))
print(
    json.dumps(
        {
            k: out[k]
            for k in ("all_passed", "checks_passed", "checks", "model_version", "max_abs_probability_difference")
        },
        indent=2,
    )
)
for k, v in checks.items():
    print(f"[{'PASS' if v else 'FAIL'}] {k}")
sys.exit(0 if out["all_passed"] else 1)
