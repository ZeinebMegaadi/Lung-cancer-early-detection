"""The shared pipeline: preprocessing behaviour, train/inference parity, serialisation."""

import numpy as np
import pytest
from conftest import example_record, records_of, write_artifact

from lung_cancer_pipeline import artifacts, model, predict


def test_derive_smoking_ever():
    import pandas as pd

    out = model.derive(pd.DataFrame({"smoking_status": ["Current", "Former", "Never", "Unknown"]}))
    assert out["smoking_ever"].tolist() == ["Ever", "Ever", "Never", "Unknown"]


def test_age_imputed_with_fit_rows_median_only(synthetic):
    a, b = synthetic.iloc[:2000], synthetic.iloc[2000:].assign(age=99.0)  # b would move the median if used
    pipe = model.build("logreg", "reduced").fit(a, a["lung_cancer"])
    med = pipe.named_steps["prep"].named_transformers_["age"].statistics_[0]
    assert med == np.nanmedian(a["age"])
    pipe.predict_proba(b)  # transforming b must not refit
    assert pipe.named_steps["prep"].named_transformers_["age"].statistics_[0] == med
    scale_a = pipe.named_steps["scale"].mean_.copy()
    both = model.build("logreg", "reduced").fit(synthetic.assign(age=synthetic["age"]), synthetic["lung_cancer"])
    assert not np.allclose(scale_a, both.named_steps["scale"].mean_)  # statistics depend only on the fit rows


def test_missing_age_equals_training_median(fitted, artifact_dir):
    m = predict.load(artifact_dir)
    med = fitted.named_steps["prep"].named_transformers_["age"].statistics_[0]
    p_none, p_med = predict.predict(m, [example_record(age=None), example_record(age=float(med))])
    assert p_none["probability"] == pytest.approx(p_med["probability"], abs=1e-12)


def test_unknown_category_is_its_own_column_and_unseen_values_are_ignored(fitted, synthetic):
    cols = model.feature_names(fitted)
    assert "education_Unknown" in cols and "diabetes_Unknown" in cols
    row = synthetic.iloc[[0]].copy()
    row["education"] = "Doctorate (not in schema)"
    Z = fitted[:-2].transform(row)  # encoder: unseen value -> all education columns 0, no crash
    edu = [i for i, c in enumerate(cols) if c.startswith("education_")]
    assert (Z[0, edu] == 0).all()


def test_unseen_value_rejected_at_inference(artifact_dir):
    m = predict.load(artifact_dir)
    with pytest.raises(ValueError, match="education must be one of"):
        predict.predict(m, [example_record(education="Doctorate")])


def test_feature_order_is_stable(synthetic):
    a = model.build("logreg", "reduced").fit(synthetic.iloc[:300], synthetic["lung_cancer"].iloc[:300])
    sub = synthetic[synthetic["sex"] != "Unknown"].iloc[:1500]  # a category absent from the fit rows
    b = model.build("logreg", "reduced").fit(sub, sub["lung_cancer"])
    assert model.feature_names(a) == model.feature_names(b)
    assert "sex_Unknown" in model.feature_names(b)


def test_training_inference_parity(fitted, synthetic, artifact_dir):
    """Scoring raw records through predict() equals scoring the training DataFrame directly."""
    m = predict.load(artifact_dir)
    rows = synthetic.iloc[:500]
    direct = fitted.predict_proba(rows)[:, 1]
    via = np.array([r["probability"] for r in predict.predict(m, records_of(rows))])
    assert np.allclose(direct, via, rtol=0, atol=1e-12)


def test_trains_and_predicts_valid_probabilities(fitted, synthetic):
    P = fitted.predict_proba(synthetic)
    assert P.shape == (len(synthetic), 2)
    assert np.isfinite(P).all() and (P >= 0).all() and (P <= 1).all() and np.allclose(P.sum(1), 1)
    assert np.array_equal(P, fitted.predict_proba(synthetic))  # repeated inference is identical


def test_xgboost_sensitivity_pipeline(synthetic):
    pytest.importorskip("xgboost")
    p = model.build("xgb", "full").fit(synthetic, synthetic["lung_cancer"]).predict_proba(synthetic)[:, 1]
    assert np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()


def test_serialisation_round_trip(fitted, synthetic, tmp_path):
    write_artifact(fitted, tmp_path)
    pipe, man = artifacts.load(tmp_path, "lr_reduced")
    assert np.array_equal(pipe.predict_proba(synthetic), fitted.predict_proba(synthetic))
    assert man["model_version"].startswith("lr_reduced@test+") and len(man["artifact_sha256"]) == 64


def test_tampered_artifact_is_refused(fitted, tmp_path):
    write_artifact(fitted, tmp_path)
    f = tmp_path / "lr_reduced.skops"
    f.write_bytes(f.read_bytes() + b"x")
    with pytest.raises(ValueError, match="SHA-256"):
        artifacts.load(tmp_path, "lr_reduced")


def test_artifact_from_another_sklearn_version_is_refused(fitted, tmp_path):
    import json

    write_artifact(fitted, tmp_path)
    f = tmp_path / "lr_reduced.json"
    man = json.loads(f.read_text())
    man["versions"]["scikit-learn"] = "0.0.1"
    f.write_text(json.dumps(man))
    with pytest.raises(ValueError, match="version mismatch"):
        artifacts.load(tmp_path, "lr_reduced")


def test_type_outside_allow_list_is_refused(fitted, tmp_path, monkeypatch):
    write_artifact(fitted, tmp_path)
    monkeypatch.setattr(artifacts, "ALLOWED_TYPES", {"numpy.dtype"})
    with pytest.raises(ValueError, match="allow-list"):
        artifacts.load(tmp_path, "lr_reduced")


def test_contributions_add_up_to_the_logit(fitted, synthetic):
    contrib, intercept = model.contributions(fitted, synthetic.iloc[:5])
    p = fitted.predict_proba(synthetic.iloc[:5])[:, 1]
    assert np.allclose(intercept + contrib.sum(axis=1), model.logit(p))
