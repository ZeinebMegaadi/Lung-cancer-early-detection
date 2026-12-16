"""Shared fixtures. `synthetic` is a small, clearly artificial dataset in the raw input schema (no NHIS data), so the
unit tests run anywhere; tests marked `data` / `artifact` use the real files and skip when they are absent."""

import os
import tempfile

# the website's state (registry, contributions, candidates) goes to a throw-away folder, never var/ of the repo;
# set before lung_cancer_pipeline.registry or api.main is imported
os.environ.setdefault("LCP_STATE_DIR", tempfile.mkdtemp(prefix="lcp_state_"))
os.environ.setdefault("LCP_ADMIN_TOKEN", "test-admin-token-0123456789")

import numpy as np  # noqa: E402
import pandas as pd
import pytest

from lung_cancer_pipeline import artifacts, model
from lung_cancer_pipeline import config as C


def make_synthetic(n=4000, seed=0):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({f: rng.choice(v, n) for f, v in C.CATEGORIES.items()})
    d["age"] = rng.uniform(18, 85, n).round()
    d.loc[rng.choice(n, 40, replace=False), "age"] = np.nan
    ever = d["smoking_status"].isin(["Current", "Former"])
    logit = -6.5 + 0.06 * (d["age"].fillna(50) - 50) + 1.4 * ever + 0.8 * (d["copd"] == "Yes")
    d["lung_cancer"] = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    d["participant"] = [f"p{i}" for i in range(n)]
    d["pooled_weight"] = rng.uniform(500, 5000, n)
    return d


def make_synthetic_cohort(n=8000, seed=1, test_fraction=0.2):
    """SYNTHETIC rows in the exact column layout of data/processed/cohort.csv.gz (what data.load_cohort reads):
    the raw-schema answers of make_synthetic() plus split, survey-design and diagnosis-timing columns. Every id starts
    with 'SYNTH_'. No NHIS record is used; the outcome is simulated from age, ever-smoking and COPD."""
    rng = np.random.default_rng(seed)
    d = make_synthetic(n, seed)
    case = d["lung_cancer"] == 1
    d["person_id"] = d["participant"] = [f"SYNTH_{i}" for i in range(n)]
    d["year"] = rng.choice(C.YEARS, n)
    d["split"] = np.where(rng.uniform(size=n) < test_fraction, "test", "train")
    d["pstrat"] = rng.integers(1, 11, n)
    d["ppsu"] = rng.integers(1, 5, n)
    d["psu"] = d["pstrat"].astype(str) + "_" + d["ppsu"].astype(str)
    d["dx_group"] = np.where(case, rng.choice(["le2", "gt2", "unknown"], n, p=[0.4, 0.5, 0.1]), "non-case")
    d["years_since_dx"] = np.where(
        d["dx_group"] == "le2", rng.integers(0, 3, n), np.where(d["dx_group"] == "gt2", rng.integers(3, 20, n), np.nan)
    )
    d["age_at_diagnosis"] = d["age"] - d["years_since_dx"]
    d["n_cancers"] = np.where(case, 1, np.nan)
    d["dx_topcoded"] = False
    return d


@pytest.fixture(scope="session")
def synthetic():
    return make_synthetic()


@pytest.fixture(scope="session")
def fitted(synthetic):
    return model.build("logreg", "reduced").fit(synthetic, synthetic["lung_cancer"])


def write_artifact(pipe, directory, prevalence=0.01, threshold=0.02):
    man = {
        "model_name": "lr_reduced",
        "run_version": "test",
        "role": "primary",
        "operating_point": "recall_0.60",
        "thresholds": {"fixed_0.5": 0.5, "recall_0.60": threshold},
        "feature_set": {"name": "reduced", "matrix_columns": model.feature_names(pipe)},
        "input_schema": {
            "fields": C.input_fields("reduced"),
            "age_range": C.AGE_RANGE,
            "categories": {f: C.CATEGORIES[f] for f in C.input_fields("reduced") if f != "age"},
        },
        "training_data": {"rows": 4000, "prevalence": prevalence},
        "versions": dict(artifacts.PINNED),
    }
    return artifacts.save(pipe, man, directory, "lr_reduced")


@pytest.fixture(scope="session")
def artifact_dir(fitted, synthetic, tmp_path_factory):
    d = tmp_path_factory.mktemp("model")
    write_artifact(fitted, d, prevalence=float(synthetic["lung_cancer"].mean()))
    return d


@pytest.fixture(scope="session")
def api_client(artifact_dir):
    os.environ["MODEL_DIR"] = str(artifact_dir)
    from fastapi.testclient import TestClient

    import api.main

    return TestClient(api.main.app)


def example_record(**kw):
    rec = {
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
    return rec | kw


def records_of(df):
    """DataFrame rows -> API-style records (age NaN -> None)."""
    cols = C.input_fields("reduced")
    return [{k: (None if k == "age" and pd.isna(v) else v) for k, v in r.items()} for r in df[cols].to_dict("records")]


requires_data = pytest.mark.skipif(not C.COHORT_FILE.exists(), reason="data/processed/cohort.csv.gz not built")
requires_artifact = pytest.mark.skipif(not (C.MODELS / "lr_reduced.json").exists(), reason="final artifact not trained")
