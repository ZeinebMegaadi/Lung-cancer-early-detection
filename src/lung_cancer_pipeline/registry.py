"""Model registry, data contributions and candidate training for the website (state under LCP_STATE_DIR).

Lifecycle of a model:      candidate (training) -> evaluated -> approved -> deployed
Lifecycle of a dataset:    submitted (pending) -> approved (immutable snapshot) | rejected (data deleted)

Rules enforced here, not only in the UI:
  - final_v1 is registered read-only as the baseline; its files are never written (they may be a read-only mount).
  - an upload never trains anything; only an administrator can approve a contribution, start training, approve a
    candidate and deploy it, each as a separate step;
  - one training job at a time (a lock), artifacts written to a fresh folder, registry written atomically;
  - a candidate is trained ONLY on its own approved snapshot (never mixed with NHIS rows, which have a different
    population), with its own internal split: CV on the snapshot's training part selects C and the threshold, the
    snapshot's test part is scored once; the deployed model is scored on the same test part for comparison.

    state/
      registry.json                       models + which one is deployed
      contributions/<id>/meta.json        provenance, status, validation report
      contributions/<id>/data.csv         validated rows (schema fields + lung_cancer; identifiers removed)
      snapshots/<sha256>/data.csv         immutable copy made at approval (content-addressed)
      candidates/<run>/lr_reduced.*       artifact + manifest (artifacts.save: skops allow-list, SHA-256)
      jobs/<id>.json                      training job status
"""

import contextlib
import json
import logging
import os
import shutil
import threading
import time
import uuid
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import log_loss
from sklearn.model_selection import StratifiedKFold, train_test_split

from . import artifacts, metrics
from . import config as C
from .model import build, feature_names

log = logging.getLogger("lcp.registry")
STATE = Path(os.environ.get("LCP_STATE_DIR", C.ROOT / "var" / "platform"))
MAX_PENDING = 20  # pending contributions kept at once (protects the disk; the admin approves or rejects)
_write = threading.Lock()
_training = threading.Lock()


def now():
    return datetime.now(UTC).isoformat(timespec="seconds")


def _save_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, default=str))
    for attempt in range(50):  # atomic on the same filesystem; Windows refuses while a reader has the file open
        try:
            os.replace(tmp, path)
            return
        except PermissionError:
            if attempt == 49:
                raise
            time.sleep(0.02)


def _load_json(path, default=None):
    return json.loads(path.read_text()) if path.exists() else default


def _summary(man):
    return {
        "model_version": man["model_version"],
        "role": man.get("role"),
        "feature_set": man.get("feature_set", {}).get("name"),
        "threshold": man["thresholds"][man["operating_point"]],
        "operating_point": man["operating_point"],
        "training_rows": man.get("training_data", {}).get("rows"),
        "training_cases": man.get("training_data", {}).get("cases"),
        "created_utc": man.get("created_utc"),
    }


# ------------------------------------------------------------------------------------------------- registry
def registry(baseline_manifest):
    """The registry, created on first use with final_v1 (the approved, deployed baseline)."""
    path = STATE / "registry.json"
    with _write:
        reg = _load_json(path)
        if reg is None:
            v = baseline_manifest["model_version"]
            reg = {
                "deployed": v,
                "models": {
                    v: {
                        **_summary(baseline_manifest),
                        "kind": "baseline",
                        "status": "deployed",
                        "location": "baseline",
                        "evaluation": "nested grouped CV (training rows) + one internal held-out test (2026-12-03)",
                        "history": [{"status": "deployed", "at": now(), "note": "registered final_v1 baseline"}],
                    }
                },
            }
            _save_json(path, reg)
    return reg


def set_status(version, status, baseline_manifest, note=""):
    """approve: evaluated -> approved. deploy: approved (or the baseline) -> deployed; the previous one -> approved."""
    registry(baseline_manifest)  # make sure it exists
    with _write:
        reg = _load_json(STATE / "registry.json")
        m = reg["models"].get(version)
        if m is None:
            raise KeyError(version)
        allowed = {"approved": {"evaluated"}, "deployed": {"approved"}}[status]
        if m["kind"] == "baseline" and status == "deployed":
            allowed = {"approved", "deployed"}  # rollback to final_v1 is always possible
        if m["status"] not in allowed:
            raise ValueError(f"cannot move a '{m['status']}' model to '{status}'")
        if status == "deployed":
            old = reg["models"][reg["deployed"]]
            if reg["deployed"] != version:
                old["status"] = "approved"
                old["history"].append({"status": "approved", "at": now(), "note": f"replaced by {version}"})
            reg["deployed"] = version
        m["status"] = status
        m["history"].append({"status": status, "at": now(), "note": note})
        _save_json(STATE / "registry.json", reg)
    return m


def candidate_dir(version, reg):
    return STATE / "candidates" / reg["models"][version]["location"]


# ------------------------------------------------------------------------------------------------- contributions
def submit_contribution(report, records, labels, source, uploader_note):
    """Store a validated, training-suitable dataset as 'pending'. Identifiers were already dropped by validation."""
    pending = [m for m in list_contributions() if m["status"] == "pending"]
    if len(pending) >= MAX_PENDING:
        raise ValueError("too many contributions are waiting for review; try again later")
    cid = uuid.uuid4().hex[:12]
    d = pd.DataFrame(records)
    d["lung_cancer"] = [int(v) for v in labels]
    folder = STATE / "contributions" / cid
    folder.mkdir(parents=True)
    d.to_csv(folder / "data.csv", index=False)
    meta = {
        "id": cid,
        "status": "pending",
        "source": source[:200],
        "note": uploader_note[:500],
        "uploaded_utc": now(),
        "rows": len(d),
        "positives": int(d["lung_cancer"].sum()),
        "schema_version": report["schema_version"],
        "feature_definitions": "input schema of the deployed model's manifest (FIELD_HELP in uploads.py)",
        "target_definition": report["target"]["definition"],
        "transformations": [
            "identifier-like, outcome-derived and unexpected columns dropped",
            "rows failing validation excluded (counted in the report)",
            "empty age -> null (imputed inside the model)",
        ],
        "validation_report": report,
        "history": [{"status": "pending", "at": now()}],
    }
    _save_json(folder / "meta.json", meta)
    return meta


def list_contributions():
    root = STATE / "contributions"
    return sorted(
        (_load_json(p / "meta.json") for p in root.iterdir() if (p / "meta.json").exists()) if root.exists() else [],
        key=lambda m: m["uploaded_utc"],
        reverse=True,
    )


def get_contribution(cid):
    if not cid.isalnum():  # ids are hex; refuses anything path-like
        raise KeyError(cid)
    meta = _load_json(STATE / "contributions" / cid / "meta.json")
    if meta is None:
        raise KeyError(cid)
    return meta


def decide_contribution(cid, approve, note=""):
    meta = get_contribution(cid)
    if meta["status"] != "pending":
        raise ValueError(f"contribution is already {meta['status']}")
    folder = STATE / "contributions" / cid
    if approve:
        from .data import file_sha256

        sha = file_sha256(folder / "data.csv")
        snap = STATE / "snapshots" / sha
        if not snap.exists():
            snap.mkdir(parents=True)
            shutil.copyfile(folder / "data.csv", snap / "data.csv")
            os.chmod(snap / "data.csv", 0o444)  # immutable by convention and by permission
        meta |= {"status": "approved", "snapshot": sha}
    else:
        (folder / "data.csv").unlink(missing_ok=True)  # retention: rejected data is deleted, provenance kept
        meta["status"] = "rejected"
    meta["history"].append({"status": meta["status"], "at": now(), "note": note[:500]})
    _save_json(folder / "meta.json", meta)
    return meta


# ------------------------------------------------------------------------------------------------- training
def get_job(jid):
    if not jid.isalnum():
        raise KeyError(jid)
    job = _load_json(STATE / "jobs" / f"{jid}.json")
    if job is None:
        raise KeyError(jid)
    return job


def list_jobs():
    root = STATE / "jobs"
    return sorted(
        (_load_json(p) for p in root.glob("*.json")) if root.exists() else [],
        key=lambda j: j["created_utc"],
        reverse=True,
    )


def recover_interrupted_jobs():
    """At start-up no job can be running (the lock is in memory), so a job file still saying 'running' was cut off by
    a restart: mark it failed instead of leaving the admin page polling forever. Returns the ids changed."""
    changed = []
    for job in list_jobs():
        if job.get("status") == "running":
            job.update(
                status="failed", error="interrupted: the server stopped before the job finished", finished_utc=now()
            )
            _save_json(STATE / "jobs" / f"{job['id']}.json", job)
            changed.append(job["id"])
    return changed


def start_training(cid, baseline_manifest, deployed_model, run_async=True):
    """Start one candidate-training job on an APPROVED contribution's snapshot. Refuses while another job runs."""
    meta = get_contribution(cid)
    if meta["status"] != "approved":
        raise ValueError("only an approved contribution (an immutable snapshot) can be used for training")
    if not _training.acquire(blocking=False):
        raise RuntimeError("a training job is already running; wait for it to finish")
    job = {"id": uuid.uuid4().hex[:12], "contribution": cid, "snapshot": meta["snapshot"], "status": "running",
           "created_utc": now(), "log": ["started"]}  # fmt: skip
    _save_json(STATE / "jobs" / f"{job['id']}.json", job)

    def work():
        try:
            man, report = train_candidate(job, baseline_manifest, deployed_model)
            job.update(status="succeeded", model_version=man["model_version"], report=report)
        except Exception as e:  # recorded on the job; the message is our own (no paths)
            log.exception("training job failed")
            # our own ValueErrors carry safe messages; anything else may contain paths, so it stays in the server log
            job.update(
                status="failed", error=str(e)[:300] if type(e) is ValueError else "internal error (see server log)"
            )
        finally:
            job["finished_utc"] = now()
            _save_json(STATE / "jobs" / f"{job['id']}.json", job)
            _training.release()

    if run_async:
        threading.Thread(target=work, daemon=True).start()
    else:
        work()
    return job


def _step(job, msg):
    job["log"].append(f"{now()} {msg}")
    _save_json(STATE / "jobs" / f"{job['id']}.json", job)


def train_candidate(job, baseline_manifest, deployed_model, seed=C.SEED):
    """The final_v1 procedure (unweighted L2 logistic regression, reduced features, C by CV log-loss, threshold at
    OOF recall >= 0.60) applied to one approved snapshot. Rows are one per person (duplicate ids were refused at
    validation), so ordinary stratified folds are participant-level folds."""
    from .data import file_sha256

    path = STATE / "snapshots" / job["snapshot"] / "data.csv"
    if file_sha256(path) != job["snapshot"]:  # a snapshot is content-addressed: any change is detected here
        raise ValueError("snapshot integrity check failed: its content no longer matches its SHA-256; not trained")
    d = pd.read_csv(path, dtype=str, keep_default_na=False)
    d["age"] = pd.to_numeric(d["age"], errors="coerce")
    y_all = d.pop("lung_cancer").astype(int).to_numpy()
    if min(y_all.sum(), (1 - y_all).sum()) < 50:
        raise ValueError("snapshot has fewer than 50 cases or non-cases")
    idx_tr, idx_te = train_test_split(np.arange(len(d)), test_size=0.2, stratify=y_all, random_state=seed)
    tr, te, y, y_te = d.iloc[idx_tr], d.iloc[idx_te], y_all[idx_tr], y_all[idx_te]
    _step(job, f"split: {len(tr)} training rows ({y.sum()} cases), {len(te)} test rows ({y_te.sum()} cases)")
    folds = list(StratifiedKFold(5, shuffle=True, random_state=seed).split(tr, y))
    oof = {c: np.full(len(y), np.nan) for c in C.LR_C_GRID}
    ll, ap = {}, {}
    for c in C.LR_C_GRID:
        lls, aps = [], []
        for a, b in folds:
            p = build("logreg", "reduced", c, seed).fit(tr.iloc[a], y[a]).predict_proba(tr.iloc[b])[:, 1]
            oof[c][b] = p
            lls.append(log_loss(y[b], p, labels=[0, 1]))
            aps.append(metrics.ranking(y[b], p)["ap"])
        ll[c], ap[c] = (
            (float(np.mean(lls)), float(np.std(lls, ddof=1))),
            (float(np.mean(aps)), float(np.std(aps, ddof=1))),
        )
    best = min(C.LR_C_GRID, key=lambda c: (ll[c][0], c))
    thr = metrics.thresholds(y, oof[best])
    _step(job, f"C={best} selected by 5-fold CV log-loss; threshold {thr['recall_0.60']:.5f} (OOF recall >= 0.60)")
    pipe = build("logreg", "reduced", best, seed).fit(tr, y)

    def evaluate(p):
        flag = (p >= thr["recall_0.60"]).astype(int)
        out = {**metrics.ranking(y_te, p), "log_loss": log_loss(y_te, p, labels=[0, 1])}
        with contextlib.suppress(Exception):  # calibration GLM can fail on degenerate small test parts
            out |= metrics.calibration(y_te, p)
        return out | {f"at_threshold_{k}": v for k, v in metrics.confusion(y_te, flag).items()}

    cand_p = pipe.predict_proba(te)[:, 1]
    cand_eval = evaluate(cand_p)
    dep_p = deployed_model.pipe.predict_proba(te)[:, 1]
    dep_eval = {**metrics.ranking(y_te, dep_p), "log_loss": log_loss(y_te, dep_p, labels=[0, 1])}
    # sampling uncertainty of the single test part (cases and non-cases resampled separately; models held fixed)
    ap_of = lambda p, i: metrics.ranking(y_te[i], p[i])["ap"]
    cand_eval["ap_ci95"] = metrics.bootstrap(y_te, lambda i: ap_of(cand_p, i), 1000, seed)
    cand_eval["ap_minus_deployed_ci95"] = metrics.bootstrap(
        y_te, lambda i: ap_of(cand_p, i) - ap_of(dep_p, i), 1000, seed
    )
    _step(job, f"bootstrap 95% CI of AP difference vs deployed: {cand_eval['ap_minus_deployed_ci95']}")
    run = f"candidate-{datetime.now(UTC).strftime('%Y%m%dT%H%M%S')}"
    schema = baseline_manifest["input_schema"]
    manifest = {
        "model_name": "lr_reduced",
        "run_version": run,
        "role": "candidate",
        "status": "evaluated (not approved)",
        "created_utc": now(),
        "model": {
            "type": "logistic regression (L2, unweighted, lbfgs)",
            "C": best,
            "C_grid": C.LR_C_GRID,
            "C_selection": C.C_SELECTION + " (5 stratified folds of the snapshot's training part)",
            "seed": seed,
            "pipeline": [s for s, _ in pipe.steps],
        },  # fmt: skip
        "feature_set": {
            "name": "reduced",
            "note": C.FEATURE_SET_NOTES["reduced"],
            "model_columns": C.FEATURE_SETS["reduced"],
            "matrix_columns": feature_names(pipe),
        },  # fmt: skip
        "input_schema": schema,
        "training_data": {
            "snapshot_sha256": job["snapshot"],
            "contribution": job["contribution"],
            "rows": int(len(y)),
            "cases": int(y.sum()),
            "prevalence": float(y.mean()),
            "split": "snapshot-internal stratified 80/20 (seed 42)",
        },  # fmt: skip
        "thresholds": thr,
        "operating_point": "recall_0.60",
        "threshold_policy": "highest threshold whose OOF recall >= 0.60 on the snapshot's training part; "
        "never chosen on the snapshot's test part",
        "cv_evaluation": {
            "ap_mean": ap[best][0],
            "ap_sd": ap[best][1],
            "log_loss_mean": ll[best][0],
            "log_loss_sd": ll[best][1],
            "folds": 5,
        },  # fmt: skip
        "snapshot_test_evaluation": cand_eval,
        "deployed_model_on_same_test": {"model_version": deployed_model.manifest["model_version"], **dep_eval},
        "versions": {**dict(artifacts.PINNED), "numpy": np.__version__, "pandas": pd.__version__},
        "limitations": [
            "Trained on an uploaded dataset, not on NHIS: its population, answer definitions and outcome must match "
            "the NHIS schema for the scores to mean the same thing.",
            "Evaluated on a single internal split of that dataset only; no external validation.",
            *baseline_manifest.get("limitations", [])[:1],
        ],
        "disclaimer": C.DISCLAIMER,
    }
    folder = STATE / "candidates" / run
    manifest = artifacts.save(pipe, manifest, folder, "lr_reduced")
    _step(job, f"saved {manifest['model_version']}")
    registry(baseline_manifest)
    with _write:
        reg = _load_json(STATE / "registry.json")
        reg["models"][manifest["model_version"]] = {
            **_summary(manifest),
            "kind": "candidate",
            "status": "evaluated",
            "location": run,
            "contribution": job["contribution"],
            "snapshot_sha256": job["snapshot"],
            "evaluation": "5-fold CV + one internal test split of the uploaded snapshot",
            "cv_ap_mean": ap[best][0],
            "test_ap": cand_eval["ap"],
            "test_roc_auc": cand_eval["roc_auc"],
            "deployed_test_ap": dep_eval["ap"],
            "history": [{"status": "candidate", "at": job["created_utc"]}, {"status": "evaluated", "at": now()}],
        }
        _save_json(STATE / "registry.json", reg)
    report = {
        "model_version": manifest["model_version"],
        "C": best,
        "cv": manifest["cv_evaluation"],
        "threshold": thr["recall_0.60"],
        "candidate_on_snapshot_test": cand_eval,
        "deployed_on_snapshot_test": manifest["deployed_model_on_same_test"],
        "test_rows": int(len(y_te)),
        "test_cases": int(y_te.sum()),
    }
    return manifest, report
