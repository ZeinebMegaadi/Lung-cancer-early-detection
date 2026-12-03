"""
Demonstration model for the Streamlit app (app.py): one logistic-regression pipeline fitted on the training rows,
saved with its feature schema, plus the encoder that turns a form record into that schema.

    python scripts/demo_model.py train      fit on the training rows -> models/demo_logreg.joblib + demo_logreg.json
    python scripts/demo_model.py validate   check the saved model, schema, encoder, input validation and the app

This is a DEMONSTRATION model, not the locked final model: the final configuration selection, threshold analysis
(E3), ablations (E4) and the held-out test evaluation have not been run. Configuration rule (fixed before fitting):
among the E2 logistic-regression configurations, exclude any with an error or a ConvergenceWarning in any inner fit
(the convergence policy proposed in the E2 audit, applied here only to choose the demo configuration), pick the best
eligible configuration per outer fold by mean inner AP, and use the configuration picked in the most outer folds
(ties: higher mean inner AP, then lower config id).
"""
import argparse
import hashlib
import json
import os
import sys
import warnings
from collections import Counter
from datetime import datetime, timezone

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(__file__))
from common import CLEAN, REFERENCE, REGIONAL, RESULTS, ROOT  # noqa: E402

MODELS_DIR = ROOT / "models"
MODEL_FILE, META_FILE = "demo_logreg.joblib", "demo_logreg.json"
TUNING = RESULTS / "modelling" / "tuning_results.csv"

# Form fields and their allowed values (exactly the categories of the training encoding; the first is the default)
CONDITIONS = ["copd", "asthma", "hypertension", "heart_disease", "diabetes"]
OPTIONS = {
    "sex": ["Female", "Male"],
    "race_ethnicity": ["White", "Hispanic", "Black", "Asian", "AIAN", "AIAN and other", "Other or multiple"],
    "education": ["High school / GED", "Less than high school", "Some college", "Bachelor", "Graduate", "Unknown"],
    "income_group": ["High", "Middle", "Low", "Below poverty"],
    "general_health": ["Excellent", "Very good", "Good", "Fair", "Poor"],
    "bmi_category": ["Healthy", "Underweight", "Overweight", "Obese", "Unknown"],
    "smoking_status": ["Never", "Former", "Current", "Unknown"],
    "ever_ecigarette": ["No", "Yes", "Unknown"],
    **{c: ["No", "Yes"] for c in CONDITIONS},
    "region": ["Northeast", "Midwest", "South", "West"],
    "year": [2019, 2020, 2021, 2022, 2023],
}
FIELDS = {"age", *OPTIONS}
AGE_MIN, AGE_MAX = 18, 85          # NHIS top-codes age at 85 ("85 or older")

LABELS = {"sex": "Sex", "race_ethnicity": "Race / ethnicity", "education": "Education", "income_group": "Income",
          "general_health": "Self-rated health", "bmi_category": "BMI category", "smoking_status": "Smoking"}
FEATURE_LABEL = {"age": "Age", "copd": "COPD, emphysema or chronic bronchitis (ever told)",
                 "asthma": "Asthma (ever)", "hypertension": "High blood pressure (ever told)",
                 "heart_disease": "Coronary heart disease (ever told)", "diabetes": "Diabetes (ever told)",
                 "ever_ecigarette": "Ever used an e-cigarette", "ever_ecigarette_unknown": "E-cigarette use unknown",
                 "pm25_mean": "Regional PM2.5 (region x year)", "smoking_rate": "Regional adult smoking rate",
                 "lung_cancer_incidence": "Regional lung-cancer incidence"}


def feature_label(col):
    for group, name in LABELS.items():
        if col.startswith(group + "_"):
            return f"{name}: {col[len(group) + 1:]} (vs {REFERENCE[group]})"
    return FEATURE_LABEL.get(col, col)


def regional_table():
    return pd.read_csv(CLEAN / "regional_context.csv").set_index(["region", "year"])[REGIONAL]


def encode(rec, features, regional):
    """Form record -> 1 x len(features) float array in the saved feature order, reproducing the training encoding:
    one-hot dummies with the documented reference categories, explicit Unknown categories where training had them,
    regional values looked up by region + survey year, and missing age left as NaN for the pipeline's own median
    imputer. Raises ValueError on a missing, extra or invalid field."""
    if set(rec) != FIELDS:
        raise ValueError(f"fields missing {sorted(FIELDS - set(rec))} / unexpected {sorted(set(rec) - FIELDS)}")
    for k, allowed in OPTIONS.items():
        if rec[k] not in allowed:
            raise ValueError(f"{k}: {rec[k]!r} is not one of {allowed}")
    age = rec["age"]
    if age is not None:
        if isinstance(age, bool) or not isinstance(age, (int, float)) or not np.isfinite(age) \
                or not AGE_MIN <= age <= AGE_MAX:
            raise ValueError(f"age must be a number from {AGE_MIN} to {AGE_MAX} (85 = 85 or older), or None if unknown")
    row = dict.fromkeys(features, 0.0)
    row["age"] = np.nan if age is None else float(age)
    for group in LABELS:
        value = rec[group]
        if value != REFERENCE[group]:
            row[f"{group}_{value}"] = 1.0           # KeyError here = encoder out of sync with the schema
    row["ever_ecigarette"] = float(rec["ever_ecigarette"] == "Yes")
    row["ever_ecigarette_unknown"] = float(rec["ever_ecigarette"] == "Unknown")
    for c in CONDITIONS:
        row[c] = float(rec[c] == "Yes")
    for c, v in regional.loc[(rec["region"], rec["year"])].items():
        row[c] = float(v)
    if set(row) != set(features):
        raise ValueError(f"encoder produced columns outside the schema: {sorted(set(row) - set(features))}")
    return np.array([[row[f] for f in features]], dtype=float)


def explain(pipe, x, features):
    """Per-feature contribution to the log-odds, relative to the average training adult (standardised value 0):
    coefficient x standardised value, after the pipeline's own imputer and scaler."""
    imp, inner = pipe.named_steps["impute"], pipe.named_steps["model"]
    scaler, lr = inner.named_steps["standardscaler"], inner.named_steps["logisticregression"]
    z = scaler.transform(imp.transform(x))[0]
    return pd.DataFrame({"feature": features, "label": [feature_label(f) for f in features],
                         "contribution": lr.coef_[0] * z})


def load_demo(models_dir=MODELS_DIR):
    """(pipeline, metadata); raises FileNotFoundError if the demo model was not trained."""
    return joblib.load(models_dir / MODEL_FILE), json.loads((models_dir / META_FILE).read_text())


def _sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ---------------------------------------------------------------- training
def choose_config():
    """Apply the module docstring's rule to the saved E2 inner-CV table."""
    t = pd.read_csv(TUNING, keep_default_na=False)
    t = t[t["model"] == "logreg"].astype({"outer_fold": int, "config": int, "inner_ap_mean": float, "inner_failed": int})
    t["eligible"] = (t["inner_failed"] == 0) & ~t["warnings"].str.contains("ConvergenceWarning")
    best = t[t["eligible"]].sort_values(["outer_fold", "inner_ap_mean", "config"], ascending=[True, False, True]) \
                           .groupby("outer_fold").first()
    counts = Counter(best["config"])
    mean_ap = t.groupby("config")["inner_ap_mean"].mean()
    config = sorted(counts, key=lambda c: (-counts[c], -mean_ap[c], c))[0]
    params = json.loads(t.loc[t["config"] == config, "params"].iloc[0])
    excluded = sorted(t.loc[~t["eligible"], "config"].unique().tolist())
    return config, params, {int(k): int(v) for k, v in best["config"].items()}, counts[config], excluded


def train():
    import modelling as m                                      # heavy imports only when training / validating
    from sklearn.exceptions import ConvergenceWarning
    config, params, per_fold, n_folds, excluded = choose_config()
    X, y, meta = m.load()                                      # training rows only (include_test=False)
    assert (meta["split"] == "train").all() and len(y) == m.CONFIG["expected_population"]["train"][0]
    features = m.feature_sets(X)["all"]
    est = m.configure("logreg", params, m.CONFIG["seed"])
    with warnings.catch_warnings():
        warnings.simplefilter("error", ConvergenceWarning)     # fail loudly; never substitute another configuration
        est.fit(X[features].to_numpy(), y)
    pipe = est.estimator_                                      # plain sklearn Pipeline: imputer -> scaler -> LR
    p = pipe.predict_proba(X[features].to_numpy())[:, 1]
    lr = pipe.named_steps["model"].named_steps["logisticregression"]
    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump(pipe, MODELS_DIR / MODEL_FILE)
    meta_out = {
        "created_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "status": "demonstration model; not the locked final model; not evaluated on the held-out test set",
        "model": "logistic regression (imputer -> StandardScaler -> LogisticRegression)",
        "selection_rule": " ".join(__doc__.split("Configuration rule (fixed before fitting):")[1].split()),
        "e2_config_id": config, "params": params, "outer_folds_choosing_it": n_folds,
        "policy_choice_per_outer_fold": per_fold, "configs_excluded_by_convergence_policy": excluded,
        "seed": m.CONFIG["seed"], "features": features, "feature_set": "all (primary, 37 features)",
        "training_rows": int(len(y)), "training_cases": int(y.sum()), "training_prevalence": float(y.mean()),
        "rows_used": "training split of the population-corrected data only (load(include_test=False))",
        "age_imputation_median": float(pipe.named_steps["impute"].statistics_[features.index("age")]),
        "intercept": float(lr.intercept_[0]), "coefficients_standardised": dict(zip(features, lr.coef_[0].tolist())),
        "training_score_quantiles": np.quantile(p, np.linspace(0, 1, 1001)).tolist(),
        "data_sha256": {f: _sha256(CLEAN / f) for f in ("nhis_lung_cancer_model_ready.csv",
                                                       "nhis_lung_cancer_clean.csv", "regional_context.csv")}
                       | {"tuning_results.csv": _sha256(TUNING)},
        "versions": m.environment()["packages"],
        "limitations": [
            "outcome = self-reported lifetime lung-cancer history in a cross-sectional survey: cases are prevalent "
            "survivors; the score is an association with that history, not a diagnosis or a future-risk estimate",
            "several inputs (smoking status, self-rated health, BMI, COPD) may be consequences of a diagnosis",
            "training is unweighted, so the probability scale reflects the NHIS sample (0.41% prevalence), not the "
            "US population (about 0.31% survey-weighted)",
            "the configuration was chosen with the E2 inner CV on the same training rows; no held-out evaluation",
            "the convergence policy used to choose it is proposed, not yet adopted by the research pipeline",
        ],
    }
    (MODELS_DIR / META_FILE).write_text(json.dumps(meta_out, indent=2))
    print(f"trained config {config} {params} on {len(y):,} rows / {y.sum()} cases; chosen in {n_folds} of 5 outer "
          f"folds; saved {MODELS_DIR / MODEL_FILE} and {META_FILE}")


# ---------------------------------------------------------------- validation
def example_record(**changes):
    rec = {k: v[0] for k, v in OPTIONS.items()} | {"age": 60}
    return rec | changes


def _record_from_clean(r):
    """Clean-file row -> form record. Fields without an Unknown option in the form (sex, self-rated health, the
    five conditions) map missing to what training encoded: the reference category / No."""
    na = lambda v: v is None or (isinstance(v, float) and np.isnan(v))  # noqa: E731
    rec = {"age": None if na(r["age"]) else float(r["age"]), "region": r["region"], "year": int(r["year"]),
           "sex": "Male" if na(r["sex"]) else r["sex"], "race_ethnicity": r["race_ethnicity"],
           "education": "Unknown" if na(r["education"]) else r["education"], "income_group": r["income_group"],
           "general_health": "Excellent" if na(r["general_health"]) else r["general_health"],
           "bmi_category": "Unknown" if na(r["bmi_category"]) else r["bmi_category"],
           "smoking_status": "Unknown" if na(r["smoking_status"]) else r["smoking_status"],
           "ever_ecigarette": "Unknown" if na(r["ever_ecigarette"]) else ("Yes" if r["ever_ecigarette"] == 1 else "No")}
    return rec | {c: "Yes" if r[c] == 1 else "No" for c in CONDITIONS}


def validate():
    import modelling as m
    results = []

    def check(name, ok, detail=""):
        results.append((name, bool(ok), detail))
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f" - {detail}" if detail else ""))

    pipe, meta = load_demo()
    features = meta["features"]
    check("saved model and metadata load", pipe is not None and meta["features"])
    check("feature order matches the model", pipe.n_features_in_ == len(features) == 37, f"{len(features)} features")
    X, y, mm = m.load()
    check("schema equals the primary feature set, in order", features == m.feature_sets(X)["all"])
    check("training data unchanged since fitting", all(_sha256((CLEAN if f != "tuning_results.csv" else TUNING.parent) / f)
                                                       == h for f, h in meta["data_sha256"].items()))
    check("model was fitted on training rows only", meta["training_rows"] == len(y) == 111565
          and meta["training_cases"] == y.sum() and (mm["split"] == "train").all())
    p = pipe.predict_proba(X[features].to_numpy())[:, 1]
    check("saved model reproduces its training-score distribution",
          np.allclose(np.quantile(p, np.linspace(0, 1, 1001)), meta["training_score_quantiles"]))

    # encoder reproduces the training encoding for every training row
    clean = pd.read_csv(CLEAN / "nhis_lung_cancer_clean.csv").set_index("person_id").loc[mm["person_id"]]
    reg = regional_table()
    enc = np.vstack([encode(_record_from_clean(r), features, reg) for r in clean.to_dict("records")])
    same = np.array_equal(enc.astype(np.float32), X[features].to_numpy(), equal_nan=True)
    mapped = int(clean["sex"].isna().sum() + clean["general_health"].isna().sum()
                 + clean[CONDITIONS].isna().any(axis=1).sum())
    check("encoder reproduces the training encoding for all training rows", same,
          f"{len(enc):,} rows; {mapped} rows had a missing value that training coded as the reference/No")
    reached = set()
    for k, vals in OPTIONS.items():
        for v in vals:
            reached |= {f for f, x in zip(features, encode(example_record(**{k: v}), features, reg)[0]) if x != 0}
    check("every schema column is reachable from the form", set(features) <= reached | {"age"})

    # inputs
    s = pipe.predict_proba(encode(example_record(), features, reg))[0, 1]
    check("valid input gives a finite score in (0, 1)", np.isfinite(s) and 0 < s < 1, f"{s:.5f}")
    bad = {"age 17": example_record(age=17), "age 86": example_record(age=86), "age text": example_record(age="60"),
           "age NaN": example_record(age=float("nan")), "unknown category": example_record(sex="Other"),
           "bad year": example_record(year=2018), "missing field": {k: v for k, v in example_record().items()
                                                                   if k != "copd"},
           "extra field": example_record() | {"screening_age_smoker": 1}}
    rejected = []
    for name, rec in bad.items():
        try:
            encode(rec, features, reg)
        except ValueError:
            rejected.append(name)
    check("invalid inputs are rejected", len(rejected) == len(bad), f"{len(rejected)}/{len(bad)}: {rejected}")
    med = meta["age_imputation_median"]
    s_none = pipe.predict_proba(encode(example_record(age=None), features, reg))[0, 1]
    s_med = pipe.predict_proba(encode(example_record(age=med), features, reg))[0, 1]
    check("unknown age is imputed with the training median, as in training", np.isclose(s_none, s_med),
          f"median {med:g}")
    c = explain(pipe, encode(example_record(), features, reg), features)
    logit = meta["intercept"] + c["contribution"].sum()
    check("explanation adds up to the model's log-odds", np.isclose(1 / (1 + np.exp(-logit)), s))

    # the app, headless: with all files, and with results and model missing
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
    check("app starts without exceptions", not at.exception, str([e.value for e in at.exception])[:200])
    at.button[0].click().run()
    check("app form returns a score", not at.exception and any("%" in mk.value for mk in at.markdown
                                                               if "research score" in mk.value.lower()))
    empty = ROOT / "results" / "modelling" / "_missing_for_test"
    os.environ["DEMO_RESULTS_DIR"], os.environ["DEMO_MODEL_DIR"] = str(empty), str(empty)
    try:
        at2 = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
        check("app runs when results and model files are missing", not at2.exception,
              str([e.value for e in at2.exception])[:200])
    finally:
        del os.environ["DEMO_RESULTS_DIR"], os.environ["DEMO_MODEL_DIR"]

    failed = [n for n, ok, _ in results if not ok]
    print(f"\n{len(results) - len(failed)}/{len(results)} checks passed" + (f"; FAILED: {failed}" if failed else ""))
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["train", "validate"])
    {"train": train, "validate": validate}[ap.parse_args().command]()
