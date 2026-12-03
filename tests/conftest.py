"""Shared fixtures. `synthetic` is a small, clearly artificial dataset in the raw input schema (no NHIS data), so the
unit tests run anywhere; tests marked `data` / `artifact` use the real files and skip when they are absent."""
import os

import numpy as np
import pandas as pd
import pytest

from lung_cancer_pipeline import artifacts, config as C, model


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


@pytest.fixture(scope="session")
def synthetic():
    return make_synthetic()


@pytest.fixture(scope="session")
def fitted(synthetic):
    return model.build("logreg", "reduced").fit(synthetic, synthetic["lung_cancer"])


def write_artifact(pipe, directory, prevalence=0.01, threshold=0.02):
    man = {"model_name": "lr_reduced", "run_version": "test", "role": "primary", "operating_point": "recall_0.60",
           "thresholds": {"fixed_0.5": 0.5, "recall_0.60": threshold},
           "feature_set": {"name": "reduced", "matrix_columns": model.feature_names(pipe)},
           "input_schema": {"fields": C.input_fields("reduced"), "age_range": C.AGE_RANGE,
                            "categories": {f: C.CATEGORIES[f] for f in C.input_fields("reduced") if f != "age"}},
           "training_data": {"rows": 4000, "prevalence": prevalence}}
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
    rec = {"age": 62, "sex": "Female", "race_ethnicity": "White", "education": "Some college",
           "income_group": "Middle", "smoking_status": "Former", "ever_ecigarette": "No", "asthma": "No",
           "hypertension": "Yes", "heart_disease": "No", "diabetes": "No"}
    return rec | kw


def records_of(df):
    """DataFrame rows -> API-style records (age NaN -> None)."""
    cols = C.input_fields("reduced")
    return [{k: (None if k == "age" and pd.isna(v) else v) for k, v in r.items()}
            for r in df[cols].to_dict("records")]


requires_data = pytest.mark.skipif(not C.COHORT_FILE.exists(), reason="data/processed/cohort.csv.gz not built")
requires_artifact = pytest.mark.skipif(not (C.MODELS / "lr_reduced.json").exists(), reason="final artifact not trained")
