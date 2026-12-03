"""
Modelling: identifying adults with a recorded lung-cancer history (NHIS 2019-2023).

The task is to identify adults who report having ever been told they had lung cancer. It is NOT diagnosis, screening
or prediction of future incidence: the cases are prevalent survivors, and many features were measured after the
diagnosis.

    python scripts/modelling.py smoke [--workers N]   checks + one timed full-size fit per variant (no performance)
    python scripts/modelling.py e1 [--workers N]      E1: exploratory screen of the 16 variants, grouped 5-fold CV
    python scripts/modelling.py e2 [--workers N]      E2: nested CV (5 outer x 3 inner grouped folds) of the shortlist
    python scripts/modelling.py e3                    E3: thresholds chosen on inner predictions, applied per outer fold
    python scripts/modelling.py e3cm                  E3 confusion matrices (outer validation, from saved E3 files)

Outputs go to results/modelling/ (figures in results/modelling/figures/); model files would go to models/
(git-ignored).

Data rules enforced here:
  - Modelling population = one row per participant. The 2020 file re-interviews 10,415 adults from 2019 (CDC
    adultlong20); load() drops their 2020 rows and keeps the 2019 ones (CDC 2020 Survey Description, Scenario 1).
    The midterm split labels are unchanged; those rows just leave the population.
  - load() returns TRAINING rows only unless include_test=True. The corrected test rows (27,962 / 111 cases) are the
    only primary final test set, reserved for one evaluation after everything is locked. The original published test
    split (29,986 / 124) is NOT independent of training (re-interviews) and is not used. The test rows were inspected
    descriptively in the midterm (rule recall/precision, PCA variance, prevalence).
  - Preprocessing that is fitted (age median imputation, scaling) lives inside each model pipeline, so it is fitted
    on the training rows of each fold only. Class ratios are counted inside every fit (PosWeight).
  - Survey-design columns live in `meta`, never in X.
"""
import argparse
import json
import logging
import os
import pickle
import platform
import sys
import threading
import warnings
import zipfile
from concurrent.futures import ProcessPoolExecutor
from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import psutil
import sklearn
from imblearn.ensemble import BalancedRandomForestClassifier
from joblib import Parallel, delayed
from scipy.stats import loguniform, uniform
from sklearn.base import BaseEstimator, ClassifierMixin, clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import ExtraTreesClassifier, HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score,
                             roc_curve)
from sklearn.model_selection import ParameterSampler, StratifiedGroupKFold
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits
from xgboost import XGBClassifier

sys.path.insert(0, os.path.dirname(__file__))
from common import CLEAN, NON_FEATURES, RANDOM_STATE, RAW, REGIONAL, RESULTS, ROOT, YEARS  # noqa: E402 (sets Agg)

OUT = RESULTS / "modelling"
FIGS = OUT / "figures"
MODELS_DIR = ROOT / "models"
log = logging.getLogger("modelling")

# ---------------------------------------------------------------- configuration (recorded in experiment_config.json)
CONFIG = {
    "seed": RANDOM_STATE,
    "outer_splits": 5,
    "inner_splits": 3,
    "n_iter": 20,                       # configurations per shortlisted model in E2
    "workers": 16,                      # one level of parallelism: tasks; every estimator uses 1 thread
    "bootstrap": 1000,                  # stratified bootstrap resamples of the pooled out-of-fold predictions
    "primary_metric": "average_precision (sklearn average_precision_score: step-wise sum, not trapezoidal PR-AUC)",
    # derived from the age/ever-smoking rule itself, so they would put the comparator inside the model
    "excluded_from_primary": ["screening_age_smoker", "screening_age_smoker_unknown"],
    # [rows, cases] after dropping the 2020 re-interview rows; load() verifies them against the data every run
    "expected_population": {"all": [139527, 570], "train": [111565, 459], "test": [27962, 111], "rows_2020": 21112},
    # (model, power): positive-class weight = (negatives / positives of the fit rows) ** power
    # 0 = unweighted, 0.5 = moderate, 1 = balanced (for XGBoost: scale_pos_weight)
    "e1_variants": [["dummy", 0], ["logreg", 0], ["logreg", 0.5], ["logreg", 1], ["tree", 0], ["tree", 1],
                    ["rf", 0], ["rf", 1], ["extra_trees", 0], ["extra_trees", 1], ["hgb", 0], ["hgb", 1],
                    ["xgb", 0], ["xgb", 0.5], ["xgb", 1], ["brf", 0]],
}

DESIGN_NOTES = {
    "population": "one row per participant: the 10,401 2020 re-interview rows of 2019 adults (CDC adultlong20) are "
                  "dropped, their 2019 rows kept (CDC 2020 Survey Description, Scenario 1). 49 cases leave with "
                  "them: 32 duplicate a 2019 case, 17 were reported in 2020 only (those adults stay as 2019 "
                  "non-cases); 5 adults were cases in 2019 and not in 2020 (kept as cases).",
    "survey_design": {
        "pooled_weight": "WTFA_A / 5; 2020: WTSA_P / 5 (CDC 2020 Survey Description, Scenario 1; CDC 2023 Survey "
                         "Description, Scenario 1). Every modelling row has a positive pooled weight.",
        "variance": "PSTRAT, PPSU unchanged across years (CDC pooling examples); psu = PSTRAT_PPSU nested; no "
                    "year-specific ids",
        "unresolved": "CDC gives 2-year (2019+2020, 2022+2023) and 2021-2023 examples, not a 2019-2023 one; that a "
                      "PSTRAT/PPSU code is the same unit every year is implied, not stated",
        "training": "unweighted; weighted metrics are a sensitivity, NOT a design-based validation"},
    "test_set": {
        "primary_final_test": "corrected test rows (27,962 / 111 cases): no participant also in training; the only "
                              "primary final test set, used once after the approach is locked",
        "original_published_test": "29,986 / 124 cases including 2,024 re-interview rows; NOT independent of "
                                   "training; not used for anything",
        "history": "test rows were inspected descriptively in the midterm (rule recall/precision, PCA variance, "
                   "prevalence), so the test set is not called untouched"},
    "preprocessing": "age median imputation (0.24% missing) and logistic-regression scaling are fitted inside each "
                     "fit's pipeline; one-hot encoding, '_unknown' flags and 0-fills are deterministic midterm "
                     "recodes (no fitted statistics)",
}


# ---------------------------------------------------------------- data
def _read_zip_csv(path, cols=None):
    with zipfile.ZipFile(path) as z:
        name = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
        d = pd.read_csv(z.open(name), usecols=(lambda c: c.upper() in cols) if cols else None)
    d.columns = d.columns.str.upper()
    return d


def survey_design():
    """Survey-design metadata per person_id, from the raw NHIS files (never used as features).

    - pooled_weight: annual WTFA_A / 5; for 2020 the partial weight WTSA_P / 5, and 0 for the 10,415 re-interviewed
      2019 adults (already counted in 2019). CDC 2020 Survey Description, "Analyzing 2020 NHIS", Scenario 1 (pool
      2019 + 2020 with WTSA_P for 2020, excluding the Followback sample); CDC 2023 Survey Description, Scenario 1
      (divide by the number of years pooled; "three or more years ... follow the same steps").
    - pstrat, ppsu: used unchanged when pooling, as in both CDC pooling examples ("Use standard variance estimation
      variables PSTRAT and PPSU for 2019 and 2020"; SAS: NEST PSTRAT PPSU). `psu` = PSTRAT_PPSU is that nested PSU.
      No year-specific PSU ids: CDC does not recode by year, and doing so would treat the same pseudo-PSU as
      independent units. That a code denotes the same unit in every year is implied by CDC's examples and by the
      re-interview pairs (identical codes in 2019 and 2020), not stated in the documentation.
    - participant: the 2019 person_id for re-interviewed 2020 rows, else the row's own person_id.
    """
    frames = []
    for y in YEARS:
        d = _read_zip_csv(RAW / "nhis" / f"adult{str(y)[-2:]}csv.zip", {"HHX", "WTFA_A", "PSTRAT", "PPSU"})
        d["year"] = y
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    try:
        part = _read_zip_csv(RAW / "nhis" / "adultpart20csv.zip")
        long = _read_zip_csv(RAW / "nhis" / "adultlong20csv.zip")
    except FileNotFoundError as e:
        raise SystemExit(f"{e.filename} missing: download adultpart20csv.zip and adultlong20csv.zip from "
                         "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Datasets/NHIS/2020/ into data/raw/nhis/")
    d["person_id"] = d["year"].astype(str) + "_" + d["HHX"]
    is20 = d["year"] == 2020
    d["reinterview_2020"] = is20 & d["HHX"].isin(long["HHX_2020"])
    assert d["reinterview_2020"].sum() == len(long) == 10415
    assert (is20 & d["HHX"].isin(part["HHX_2020"])).sum() == len(part) == is20.sum() - len(long)
    d["participant"] = d["person_id"].map(dict(zip("2020_" + long["HHX_2020"], "2019_" + long["HHX_2019"]))) \
                                     .fillna(d["person_id"])
    w = d["WTFA_A"].where(~is20, d["HHX"].map(part.set_index("HHX_2020")["WTSA_P"]))
    d["pooled_weight"] = w.fillna(0.0) / len(YEARS)
    d["pstrat"], d["ppsu"] = d["PSTRAT"], d["PPSU"]
    d["psu"] = d["PSTRAT"].astype(str) + "_" + d["PPSU"].astype(str)
    return d[["person_id", "participant", "reinterview_2020", "pooled_weight", "pstrat", "ppsu", "psu"]]


def load(include_test=False):
    """(X, y, meta) of the corrected modelling population: X = every candidate feature column (float32 DataFrame;
    pick columns with feature_sets; `age` keeps its gaps for in-pipeline imputation), y = 0/1 array, meta =
    person_id, split, year, survey design, age / smoking_status for the rule. Verifies the population counts.
    Test rows are dropped unless include_test=True."""
    m = pd.read_csv(CLEAN / "nhis_lung_cancer_model_ready.csv")
    c = pd.read_csv(CLEAN / "nhis_lung_cancer_clean.csv", usecols=["person_id", "year", "age", "smoking_status"])
    meta = m[list(NON_FEATURES)].merge(c, on="person_id", how="left", validate="one_to_one") \
                                .merge(survey_design(), on="person_id", how="left", validate="one_to_one")
    assert meta["participant"].notna().all() and meta["year"].notna().all(), "rows without survey-design metadata"
    assert m["person_id"].is_unique

    # population correction: one row per participant (drop the 2020 re-interview rows, keep 2019)
    pop = ~meta["reinterview_2020"].to_numpy()
    m, meta = m[pop].reset_index(drop=True), meta[pop].reset_index(drop=True)
    y = m["lung_cancer"].to_numpy(int)
    exp = CONFIG["expected_population"]
    for part, mask in {"all": np.ones(len(y), bool), "train": (meta["split"] == "train").to_numpy(),
                       "test": (meta["split"] == "test").to_numpy()}.items():
        assert [int(mask.sum()), int(y[mask].sum())] == exp[part], f"{part}: {mask.sum()} rows, {y[mask].sum()} cases"
    assert (meta["year"] == 2020).sum() == exp["rows_2020"] and not meta["reinterview_2020"].any()
    assert meta["participant"].is_unique, "a participant has more than one row"
    assert (meta["pooled_weight"] > 0).all(), "row without a positive pooled weight"

    X = m.drop(columns=list(NON_FEATURES))
    ok = meta["age"].notna()
    assert (X.loc[ok, "age"] == meta.loc[ok, "age"]).all()
    X["age"] = meta["age"]          # gaps back in: the midterm filled them with the median of ALL training rows
    X["smoking_status_Unknown"] = meta["smoking_status"].isna().astype(int)   # replaces screening_age_smoker_unknown
    X["ever_smoker"] = X["smoking_status_Current"] + X["smoking_status_Former"]
    assert not X.drop(columns="age").isna().any().any()
    X = X.astype(np.float32)

    keep = np.ones(len(m), bool) if include_test else (meta["split"] == "train").to_numpy()
    log.info(f"loaded {keep.sum():,} rows ({'train + test' if include_test else 'train only'}), {y[keep].sum()} cases "
             f"(population corrected: one row per participant)")
    return X[keep].reset_index(drop=True), y[keep], meta[keep].reset_index(drop=True)


SMOKING = ["smoking_status_Current", "smoking_status_Former"]
REVERSE_CAUSATION = ("general_health_", "bmi_category_", "copd")   # + Current/Former, collapsed to ever_smoker

# Why each set exists. Smoking coding everywhere: never smokers are the all-zero reference and unknown smoking
# status always has its own indicator (smoking_status_Unknown), so unknown is never read as never.
FEATURE_SET_NOTES = {
    "all": "primary: the 38 midterm features minus screening_age_smoker(_unknown) (derived from the comparator rule) "
           "plus smoking_status_Unknown (the unknown-smoking marker those columns carried); smoking = Current, "
           "Former, Unknown vs Never",
    "no_reverse_causation": "all minus general_health_*, bmi_category_*, copd (measured at interview or ever-told, "
                            "possibly consequences of the diagnosis), with Current/Former collapsed to ever_smoker "
                            "(quitting after diagnosis moves Current -> Former, but not ever -> never)",
    "ever_smoker": "all with Current/Former collapsed to ever_smoker only (isolates the smoking-status part)",
    "no_regional": "all minus pm25_mean, smoking_rate, lung_cancer_incidence (region x year aggregates)",
    "rule_inputs": "the comparator's inputs as features: age, ever_smoker, smoking_status_Unknown",
    "with_rule_flags": "sensitivity: all plus screening_age_smoker(_unknown), to see whether the rule-derived flags "
                       "add anything",
}


def feature_sets(X):
    """Named feature lists (see FEATURE_SET_NOTES)."""
    base = [c for c in X.columns if c not in CONFIG["excluded_from_primary"] + ["ever_smoker"]]
    collapse = lambda cols: [c for c in cols if c not in SMOKING] + ["ever_smoker"]  # noqa: E731
    return {
        "all": base,
        "no_reverse_causation": collapse([c for c in base if not c.startswith(REVERSE_CAUSATION)]),
        "ever_smoker": collapse(base),
        "no_regional": [c for c in base if c not in REGIONAL],
        "rule_inputs": ["age", "ever_smoker", "smoking_status_Unknown"],
        "with_rule_flags": base + CONFIG["excluded_from_primary"],
    }


def uspstf_proxy(meta):
    """USPSTF-age/ever-smoking proxy (comparator, not a model): age 50-80 and current or former smoker.
    The 2021 USPSTF rule also needs >= 20 pack-years and quitting within 15 years; NHIS lacks pack-years for most
    adults, so the proxy over-includes light and long-ago smokers. Unknown age or smoking -> not flagged."""
    return (meta["age"].between(50, 80) & meta["smoking_status"].isin(["Current", "Former"])).to_numpy(int)


def outer_folds(y, groups, n_splits=None, seed=None):
    """Stratified folds that never split a participant (a no-op grouping once each participant has one row; kept so
    the guarantee does not depend on the population correction)."""
    cv = StratifiedGroupKFold(n_splits or CONFIG["outer_splits"], shuffle=True, random_state=seed or CONFIG["seed"])
    return list(cv.split(np.zeros(len(y)), y, groups))


# ---------------------------------------------------------------- models
class PosWeight(ClassifierMixin, BaseEstimator):
    """Fit `estimator` with the positive class weighted (negatives / positives) ** power, counted on the rows passed
    to THIS fit, so every outer or inner fold uses its own ratio. `param` is the estimator's weight parameter:
    a class_weight-style name gets {0: 1, 1: w}, XGBoost's scale_pos_weight gets w. power 0 = unweighted."""

    def __init__(self, estimator=None, param=None, power=0.0):
        self.estimator, self.param, self.power = estimator, param, power

    def fit(self, X, y):
        y = np.asarray(y)
        self.classes_ = np.unique(y)
        self.ratio_ = (y == 0).sum() / (y == 1).sum()
        self.weight_ = self.ratio_ ** self.power if self.param else 1.0
        est = clone(self.estimator)
        if self.param and self.power:
            est.set_params(**{self.param: self.weight_ if self.param.endswith("scale_pos_weight")
                              else {0: 1.0, 1: self.weight_}})
        self.estimator_ = est.fit(X, y)
        return self

    def predict_proba(self, X):
        return self.estimator_.predict_proba(X)

    def predict(self, X):
        return (self.predict_proba(X)[:, 1] >= 0.5).astype(int)


def registry(seed=RANDOM_STATE):
    """name -> (estimator, weight parameter or None). E1 starting configurations: library defaults except where
    tree size is capped to keep the initial screen cheap. Every estimator is single-threaded (parallelism is
    over folds / configurations)."""
    trees = dict(n_estimators=300, min_samples_leaf=5, max_features="sqrt", n_jobs=1, random_state=seed)
    return {
        "dummy": (DummyClassifier(strategy="prior"), None),
        "logreg": (make_pipeline(StandardScaler(), LogisticRegression(C=1.0, max_iter=5000, random_state=seed)),
                   "logisticregression__class_weight"),
        "tree": (DecisionTreeClassifier(max_depth=6, min_samples_leaf=50, random_state=seed), "class_weight"),
        "rf": (RandomForestClassifier(**trees), "class_weight"),
        "extra_trees": (ExtraTreesClassifier(**trees), "class_weight"),
        "hgb": (HistGradientBoostingClassifier(max_iter=200, learning_rate=0.05, early_stopping=False,
                                               random_state=seed), "class_weight"),
        "xgb": (XGBClassifier(tree_method="hist", n_estimators=300, learning_rate=0.05, max_depth=4, n_jobs=1,
                              random_state=seed), "scale_pos_weight"),
        # every tree: bootstrap of the fit rows with the majority class undersampled to the minority count
        "brf": (BalancedRandomForestClassifier(n_estimators=300, sampling_strategy="all", replacement=True,
                                               bootstrap=False, n_jobs=1, random_state=seed), None),
    }


def make(name, power=0.0, seed=RANDOM_STATE):
    """Registry model behind a median imputer (only `age` has gaps), both fitted on the fit rows only."""
    est, param = registry(seed)[name]
    pipe = Pipeline([("impute", SimpleImputer(strategy="median")), ("model", est)])
    return PosWeight(pipe, param and f"model__{param}", power)


def configure(name, params, seed=RANDOM_STATE):
    """make() with hyperparameters set: `power` goes to PosWeight, the rest to the registry model."""
    p = dict(params)
    est = make(name, p.pop("power", 0.0), seed)
    pre = "estimator__model__" + ("logisticregression__" if name == "logreg" else "")
    return est.set_params(**{pre + k: v for k, v in p.items()})


def variant_id(name, power):
    label = {"dummy": "prior", "brf": "undersampled"}.get(name) or {0: "unweighted", 0.5: "moderate", 1: "balanced"}[power]
    return f"{name}:{label}"


RULE = "uspstf_proxy:rule"


# ---------------------------------------------------------------- metrics
def ranking_metrics(y, p, w=None):
    """AP (step-wise average precision) and ROC-AUC, with the prevalence AP should be read against.
    w = survey weights for the weighted sensitivity (NOT a design-based validation)."""
    return {"ap": average_precision_score(y, p, sample_weight=w), "roc_auc": roc_auc_score(y, p, sample_weight=w),
            "prevalence": float(np.average(y, weights=w))}


def threshold_metrics(y, flag, w=None):
    """Confusion matrix and rates of a 0/1 decision (threshold, workload or the USPSTF proxy)."""
    tn, fp, fn, tp = confusion_matrix(y, flag, labels=[0, 1], sample_weight=w).ravel()
    div = lambda a, b: a / b if b else np.nan  # noqa: E731
    prec, rec = div(tp, tp + fp), div(tp, tp + fn)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn, "flagged_pct": 100 * div(tp + fp, tp + fp + fn + tn),
            "precision": prec, "recall": rec, "specificity": div(tn, tn + fp),
            "f1": div(2 * prec * rec, prec + rec) if tp else 0.0}


def top_fraction(p, frac):
    """Flag the top `frac` of rows by score (a retrospective workload, not a deployable probability threshold);
    ties at the cut are broken by row order."""
    flag = np.zeros(len(p), int)
    flag[np.argsort(-p, kind="stable")[:int(np.ceil(frac * len(p)))]] = 1
    return flag


# ---------------------------------------------------------------- cross-validation engine
def _fit_predict(name, params, X, y, tr, va, seed):
    """Fit on rows tr, predict rows va: (proba or None, fit s, predict s, error text, warning text). Failures are
    returned, not raised. params = hyperparameters incl. 'power' (see configure)."""
    with threadpool_limits(1), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        try:
            t = perf_counter()
            est = configure(name, params, seed).fit(X[tr], y[tr])
            fit_s = perf_counter() - t
            t = perf_counter()
            p = est.predict_proba(X[va])[:, 1]
            out = (p, fit_s, perf_counter() - t, "")
        except Exception as e:  # noqa: BLE001 - recorded per fold, never silently dropped
            out = (None, np.nan, np.nan, f"{type(e).__name__}: {e}"[:300])
    return (*out, "; ".join(sorted({f"{w.category.__name__}: {str(w.message)[:150]}" for w in caught})))


def cross_val_oof(variants, X, y, folds, workers=None, w=None, seed=RANDOM_STATE):
    """Out-of-fold probabilities for every (model, power) variant, and one row per variant x fold (times, errors,
    warnings, AP / ROC-AUC / prevalence, and their survey-weighted versions when w is given). X is a numpy array.
    All variant x fold fits run as one flat set of single-threaded tasks."""
    tasks = [(v, k) for v in variants for k in range(len(folds))]
    res = Parallel(n_jobs=min(workers or CONFIG["workers"], len(tasks)))(
        delayed(_fit_predict)(v[0], {"power": v[1]}, X, y, folds[k][0], folds[k][1], seed) for v, k in tasks)
    oof, rows = {variant_id(*v): np.full(len(y), np.nan) for v in variants}, []
    for ((name, power), k), (p, fit_s, pred_s, err, warn) in zip(tasks, res):
        va = folds[k][1]
        row = {"variant": variant_id(name, power), "model": name, "power": power, "fold": k, "n_val": len(va),
               "positives": int(y[va].sum()), "fit_s": fit_s, "predict_s": pred_s, "error": err, "warnings": warn}
        if p is not None:
            oof[row["variant"]][va] = p
            row.update(ranking_metrics(y[va], p))
            if w is not None:
                row.update({f"{m}_w": v for m, v in ranking_metrics(y[va], p, w[va]).items()})
        rows.append(row)
    return oof, pd.DataFrame(rows)


def _bootstrap_chunk(seeds, y, P):
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    out = []
    for s in seeds:
        rng = np.random.default_rng(s)
        d = np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])
        out.append([average_precision_score(y[d], P[d, j]) for j in range(P.shape[1])])
    return out


def bootstrap_ap(y, scores, n, workers, seed=RANDOM_STATE):
    """AP of each score column on `n` stratified bootstrap resamples of the pooled out-of-fold rows (resampling unit:
    the row = the participant after the population correction; positives and negatives resampled separately).
    Limits: the fold models are treated as fixed (no refitting), fold-to-fold calibration differences are pooled,
    and PSU clustering is ignored, so the intervals are too narrow."""
    names = list(scores)
    P = np.column_stack([scores[k] for k in names])
    seeds = np.random.SeedSequence(seed).generate_state(n)
    chunks = Parallel(n_jobs=workers)(delayed(_bootstrap_chunk)(seeds[i::workers], y, P) for i in range(workers))
    return pd.DataFrame([r for c in chunks for r in c], columns=names)


# ---------------------------------------------------------------- environment record
def environment():
    import imblearn
    import xgboost
    return {"python": sys.version.split()[0], "platform": platform.platform(), "processor": platform.processor(),
            "logical_cpus": os.cpu_count(), "ram_gb": round(psutil.virtual_memory().total / 2**30, 1),
            "packages": {"numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__,
                         "xgboost": xgboost.__version__, "imbalanced-learn": imblearn.__version__}}


def write_config(section, payload):
    """Update results/modelling/experiment_config.json: shared config, environment, design notes, plus one section
    per command (smoke, e1, ...), so earlier sections are kept."""
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "experiment_config.json"
    cfg = json.loads(path.read_text()) if path.exists() else {}
    cfg = {k: v for k, v in cfg.items() if k not in ("stage", "smoke_workers")}   # pre-section layout
    cfg.update({"config": CONFIG, "environment": environment(), "design": DESIGN_NOTES, section: payload})
    path.write_text(json.dumps(cfg, indent=2, default=str))


class MemWatch(threading.Thread):
    """Samples system-wide used RAM every 0.5 s (workers included); peak_gb_above_start is approximate."""

    def __init__(self):
        super().__init__(daemon=True)
        self.start_used = self.peak = psutil.virtual_memory().used
        self.done = threading.Event()

    def run(self):
        while not self.done.wait(0.5):
            self.peak = max(self.peak, psutil.virtual_memory().used)

    def stop(self):
        self.done.set()
        self.join()
        return round((self.peak - self.start_used) / 2**30, 2)


def _peak_mb():
    mi = psutil.Process().memory_info()
    return getattr(mi, "peak_wset", mi.rss) / 2**20   # ponytail: Windows peak; on Linux this is current RSS


def _timed_fit(name, power, X, y, tr, va, seed):
    """One full-size fold fit in a fresh process (so the peak memory is this fit's own)."""
    before = _peak_mb()
    with threadpool_limits(1):
        t = perf_counter()
        est = make(name, power, seed).fit(X[tr], y[tr])
        fit_s = perf_counter() - t
        t = perf_counter()
        proba = est.predict_proba(X[va])
        pred_s = perf_counter() - t
    p = proba[:, 1]
    return {"model": name, "power": power, "fit_s": round(fit_s, 2), "predict_s": round(pred_s, 3),
            "peak_mem_mb": round(_peak_mb(), 0), "mem_before_fit_mb": round(before, 0),
            "model_mb": round(len(pickle.dumps(est)) / 2**20, 2), "n_fit": len(tr), "n_pred": len(p),
            "proba_valid": bool(np.isfinite(proba).all() and (proba >= 0).all() and (proba <= 1).all()
                                and np.allclose(proba.sum(1), 1, atol=1e-5)),
            "proba_min": float(p.min()), "proba_max": float(p.max()), "n_distinct": int(len(np.unique(p))),
            "fold_ratio": round(est.ratio_, 2), "weight_used": round(est.weight_, 2)}


# ---------------------------------------------------------------- smoke test
def smoke(workers):
    """Checks the population, folds, design metadata, feature sets, comparator, metrics and every E1 variant; then
    times one full-size fold fit per variant. Reports no performance numbers (those belong to E1)."""
    seed = CONFIG["seed"]

    # corrected population (counts are verified inside load); test rows only counted, never modelled
    _, y_all, meta_all = load(include_test=True)
    train_part = set(meta_all.loc[meta_all["split"] == "train", "participant"])
    test_part = set(meta_all.loc[meta_all["split"] == "test", "participant"])
    assert not train_part & test_part, "participant in both train and test"
    assert not meta_all["reinterview_2020"].any() and meta_all["participant"].is_unique
    assert (meta_all["pooled_weight"] > 0).all()
    log.info(f"population: {len(y_all):,} rows / {y_all.sum()} cases; 2020 rows {(meta_all['year'] == 2020).sum():,}, "
             f"0 re-interviews, 0 duplicate participants, 0 train/test participant overlap, all pooled weights > 0")
    del y_all, meta_all

    X, y, meta = load()
    sets = feature_sets(X)
    cols = sets["all"]
    log.info(f"feature sets: " + ", ".join(f"{k} {len(v)}" for k, v in sets.items()))

    # data and design metadata
    assert (meta["split"] == "train").all() and [len(y), int(y.sum())] == CONFIG["expected_population"]["train"]
    assert set(np.unique(X[cols].drop(columns=["age"] + REGIONAL).to_numpy())) <= {0, 1}

    # feature sets: exactly the intended columns
    kept = pd.read_csv(CLEAN / "final_features.csv").query("decision == 'KEEP'")["column"]
    assert set(cols) == set(kept) - set(CONFIG["excluded_from_primary"]) | {"smoking_status_Unknown"}
    assert len(cols) == len(set(cols)) == 37
    for name in ("all", "no_reverse_causation", "ever_smoker", "no_regional", "rule_inputs"):
        assert not set(sets[name]) & set(CONFIG["excluded_from_primary"]), f"{name} contains a rule flag"
    reverse = {"general_health_Fair", "general_health_Good", "general_health_Poor", "general_health_Very good",
               "bmi_category_Obese", "bmi_category_Overweight", "bmi_category_Underweight", "bmi_category_Unknown",
               "copd"}
    expected_diff = {  # set: (removed from 'all', added)
        "no_reverse_causation": (reverse | set(SMOKING), {"ever_smoker"}),
        "ever_smoker": (set(SMOKING), {"ever_smoker"}),
        "no_regional": (set(REGIONAL), set()),
        "with_rule_flags": (set(), set(CONFIG["excluded_from_primary"])),
    }
    for name, (removed, added) in expected_diff.items():
        assert (set(cols) - set(sets[name]), set(sets[name]) - set(cols)) == (removed, added), name
    assert sets["rule_inputs"] == ["age", "ever_smoker", "smoking_status_Unknown"]

    # unknown smoking status is never recoded as never smoking, in any set
    unknown, never = meta["smoking_status"].isna().to_numpy(), (meta["smoking_status"] == "Never").to_numpy()
    assert (X["smoking_status_Unknown"].to_numpy() == unknown).all() and unknown.sum() > 0
    assert (X.loc[unknown, SMOKING + ["ever_smoker"]] == 0).all().all()
    assert (X.loc[never, SMOKING + ["ever_smoker", "smoking_status_Unknown"]] == 0).all().all()
    assert (X["ever_smoker"].to_numpy() == meta["smoking_status"].isin(["Current", "Former"]).to_numpy()).all()
    for name, s in sets.items():
        if set(s) & set(SMOKING + ["ever_smoker"]):
            assert "smoking_status_Unknown" in s, f"{name}: unknown smoking would merge into never"

    # comparator: same flag as the midterm screening_age_smoker column; flag rate = workload for E3
    rule = uspstf_proxy(meta)
    assert (rule == X["screening_age_smoker"].to_numpy(int)).all()
    workload = rule.mean()
    log.info(f"USPSTF proxy flags {100 * workload:.2f}% of training rows (E3 workload)")

    # folds: grouped by participant, stratified
    folds = outer_folds(y, meta["participant"])
    fold_of = np.full(len(y), -1)
    for k, (tr, va) in enumerate(folds):
        assert fold_of[va].max() == -1      # every row validated exactly once
        fold_of[va] = k
        assert not set(meta["participant"].iloc[tr]) & set(meta["participant"].iloc[va])
    assert (fold_of >= 0).all()
    assert pd.Series(fold_of).groupby(meta["participant"]).nunique().eq(1).all(), "participant in two folds"
    fold_prev = [y[va].mean() for _, va in folds]
    assert max(fold_prev) - min(fold_prev) < 0.001
    log.info(f"5 grouped folds: sizes {[len(va) for _, va in folds]}, positives {[int(y[va].sum()) for _, va in folds]}")

    # metric helpers on a known case
    yt, pt = np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8])
    assert np.isclose(ranking_metrics(yt, pt)["ap"], 0.8333333) and np.isclose(ranking_metrics(yt, pt)["roc_auc"], 0.75)
    assert threshold_metrics(yt, top_fraction(pt, 0.5))["recall"] == 0.5

    # every variant on a small ENRICHED sample (ratio 50, unlike the full ~242) -> weights and the age imputer must
    # follow the fit rows
    rng = np.random.default_rng(seed)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    fit_idx = np.concatenate([rng.choice(pos, 100, replace=False), rng.choice(neg, 5000, replace=False)])
    rest = np.setdiff1d(np.arange(len(y)), fit_idx)
    val_idx = rng.choice(rest, 3000, replace=False)
    Xa = X[cols].to_numpy()
    age_i = cols.index("age")
    assert np.isnan(Xa[:, age_i]).any()
    for name, power in CONFIG["e1_variants"]:
        est = make(name, power, seed).fit(Xa[fit_idx], y[fit_idx])
        assert est.ratio_ == 50.0, est.ratio_
        pipe = est.estimator_
        assert np.isclose(pipe.named_steps["impute"].statistics_[age_i], np.nanmedian(Xa[fit_idx, age_i]))
        if est.param and power:
            got = pipe.get_params()[est.param]
            assert np.isclose(got if np.isscalar(got) else got[1], 50.0 ** power)
        if name == "brf":     # each tree sees a 1:1 undersample drawn from the fit rows only
            for s in pipe.named_steps["model"].samplers_[:20]:
                assert np.bincount(y[fit_idx][s.sample_indices_]).tolist() == [100, 100]
        if name == "dummy":
            assert np.allclose(est.predict_proba(Xa[val_idx])[:, 1], 100 / 5100)
        p = est.predict_proba(Xa[val_idx])
        assert p.shape == (3000, 2) and np.isfinite(p).all() and (p >= 0).all() and (p <= 1).all()
        assert name == "dummy" or len(np.unique(p[:, 1])) > 1
    log.info("all variants: fit-local class ratio, weights, age imputer, BRF 1:1 undersampling and probabilities OK")

    # CV engine (parallel path) on the same small sample
    sub_folds = outer_folds(y[fit_idx], meta["participant"].iloc[fit_idx], n_splits=2)
    oof, per_fold = cross_val_oof([("logreg", 1)], Xa[fit_idx], y[fit_idx], sub_folds, workers=2,
                                  w=meta["pooled_weight"].to_numpy()[fit_idx])
    assert np.isfinite(oof["logreg:balanced"]).all() and len(per_fold) == 2 and (per_fold["error"] == "").all()
    assert {"ap_w", "roc_auc_w"} <= set(per_fold.columns)

    # full-size timing: one real fold per variant, each in a fresh process
    tr, va = folds[0]
    with ProcessPoolExecutor(max_workers=workers, max_tasks_per_child=1) as ex:
        jobs = [ex.submit(_timed_fit, n, pw, Xa, y, tr, va, seed) for n, pw in CONFIG["e1_variants"]]
        timing = pd.DataFrame([j.result() for j in jobs])
    assert timing["proba_valid"].all()
    OUT.mkdir(parents=True, exist_ok=True)
    timing.to_csv(OUT / "smoke_test.csv", index=False)
    log.info("\n" + timing.to_string(index=False))

    # XGBoost GPU: informational only, never a dependency
    try:
        XGBClassifier(device="cuda", tree_method="hist", n_estimators=5).fit(Xa[fit_idx], y[fit_idx])
        gpu = "xgboost device='cuda' fit OK (not used: CPU is the default)"
    except Exception as e:  # noqa: BLE001 - any failure just means 'no GPU path'
        gpu = f"xgboost CUDA unavailable: {type(e).__name__}: {str(e)[:120]}"
    log.info(gpu)

    write_config("smoke", {"workload_fraction": workload, "workers": workers, "xgboost_gpu": gpu,
                           "feature_sets": {k: {"n": len(v), "why": FEATURE_SET_NOTES[k], "columns": v}
                                            for k, v in sets.items()}})
    log.info(f"smoke test passed; wrote {OUT / 'smoke_test.csv'} and experiment_config.json")


# ---------------------------------------------------------------- E1: exploratory model screen
FAMILY_COLOR = dict(zip(["logreg", "tree", "rf", "extra_trees", "hgb", "xgb", "brf"],   # validated categorical order
                        ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6"]))
FAMILY_COLOR.update({"dummy": "#8a8985", "uspstf_proxy": "#0b0b0b"})
WEIGHT_MARKER = {"unweighted": "o", "moderate": "s", "balanced": "^", "undersampled": "D", "prior": "X", "rule": "*"}


def _summarise(folds_df, y, oof, w):
    """One row per variant: fold mean / SD and pooled out-of-fold metrics (unweighted and survey-weighted)."""
    rows = []
    for v, g in folds_df.groupby("variant", sort=False):
        ok = g["error"] == ""
        r = {"variant": v, "model": g["model"].iloc[0], "folds_ok": int(ok.sum()), "folds_failed": int((~ok).sum()),
             "fit_s_mean": g["fit_s"].mean(), "predict_s_mean": g["predict_s"].mean(),
             "warnings": "; ".join(sorted({x for x in g["warnings"] if x}))}
        for m in ("ap", "roc_auc", "ap_w", "roc_auc_w"):
            r[f"{m}_fold_mean"], r[f"{m}_fold_sd"] = g.loc[ok, m].mean(), g.loc[ok, m].std(ddof=1)
        if ok.all():
            r.update({f"{m}_pooled": x for m, x in ranking_metrics(y, oof[v]).items()})
            r.update({f"{m}_pooled_w": x for m, x in ranking_metrics(y, oof[v], w).items()})
        rows.append(r)
    return pd.DataFrame(rows)


def _figures(y, oof, comp, folds_df, rule):
    FIGS.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
                         "grid.color": "#e6e6e3", "grid.linewidth": 0.6, "font.size": 10})
    prev = y.mean()
    ml = comp[~comp["model"].isin(["dummy", "uspstf_proxy"])]
    best = ml.loc[ml.groupby("model")["ap_pooled"].idxmax()].sort_values("ap_pooled", ascending=False)
    rule_m = threshold_metrics(y, rule)
    fpr_rule = rule_m["fp"] / (rule_m["fp"] + rule_m["tn"])

    for kind in ("pr", "roc"):
        fig, ax = plt.subplots(figsize=(7, 5.5))
        for _, r in best.iterrows():
            a, b, _ = precision_recall_curve(y, oof[r.variant]) if kind == "pr" else roc_curve(y, oof[r.variant])
            xs, ys = (b, a) if kind == "pr" else (a, b)
            stat = r.ap_pooled if kind == "pr" else r.roc_auc_pooled
            ax.plot(xs, ys, color=FAMILY_COLOR[r.model], lw=1.5,
                    label=f"{r.variant}  ({'AP' if kind == 'pr' else 'AUC'} {stat:.3f})")
        if kind == "pr":
            ax.axhline(prev, color=FAMILY_COLOR["dummy"], ls="--", lw=1.2, label=f"prevalence = dummy AP ({prev:.4f})")
            ax.plot(rule_m["recall"], rule_m["precision"], "*", ms=12, color=FAMILY_COLOR["uspstf_proxy"],
                    label=f"USPSTF-age/ever-smoking proxy (recall {rule_m['recall']:.2f}, precision "
                          f"{rule_m['precision']:.3f})")
            # ponytail: y capped at 0.3; precision at recall < 0.02 rests on 1-9 cases and spikes to 1
            ax.set(xlabel="Recall", ylabel="Precision (axis capped at 0.3)", ylim=(0, 0.3))
        else:
            ax.plot([0, 1], [0, 1], color=FAMILY_COLOR["dummy"], ls="--", lw=1.2, label="chance (AUC 0.5)")
            ax.plot(fpr_rule, rule_m["recall"], "*", ms=12, color=FAMILY_COLOR["uspstf_proxy"],
                    label="USPSTF-age/ever-smoking proxy")
            ax.set(xlabel="False-positive rate (1 - specificity)", ylabel="True-positive rate (recall)")
        ax.set_title(f"E1 {'precision-recall' if kind == 'pr' else 'ROC'} curves: pooled out-of-fold predictions, "
                     f"training rows\n(best weighting per model family; {len(y):,} adults, {y.sum()} cases)", fontsize=10)
        ax.legend(fontsize=8, frameon=False, loc="upper right" if kind == "pr" else "lower right")
        fig.tight_layout()
        fig.savefig(FIGS / f"e1_{kind}_curves.png", dpi=150)
        plt.close(fig)

    # AP by fold
    order = comp.sort_values("ap_fold_mean")["variant"].tolist()
    fig, ax = plt.subplots(figsize=(7, 6.5))
    for i, v in enumerate(order):
        g = folds_df[(folds_df["variant"] == v) & (folds_df["error"] == "")]
        c = FAMILY_COLOR[g["model"].iloc[0]]
        ax.scatter(g["ap"], np.full(len(g), i), s=18, color=c, alpha=0.55, linewidths=0)
        ax.plot(g["ap"].mean(), i, "|", ms=14, mew=2.5, color=c)
    ax.axvline(prev, color=FAMILY_COLOR["dummy"], ls="--", lw=1.2)
    ax.text(prev, len(order) - 0.4, " prevalence", color="#52514e", fontsize=8, va="bottom")
    ax.set_yticks(range(len(order)), order, fontsize=8)
    ax.set(xlabel="Average precision (dots = 5 folds, bar = mean)")
    ax.set_title("E1 average precision by fold (grouped 5-fold CV, training rows)", fontsize=10)
    fig.tight_layout()
    fig.savefig(FIGS / "e1_ap_by_fold.png", dpi=150)
    plt.close(fig)

    # fit time vs AP
    fig, ax = plt.subplots(figsize=(7, 5))
    t = comp[comp["model"] != "uspstf_proxy"]
    for _, r in t.iterrows():
        ax.scatter(max(r.fit_s_mean, 1e-2), r.ap_pooled, s=55, color=FAMILY_COLOR[r.model],
                   marker=WEIGHT_MARKER[r.variant.split(":")[1]], edgecolors="#fcfcfb", linewidths=1)
    for m in t["model"].unique():
        ax.scatter([], [], color=FAMILY_COLOR[m], marker="o", label=m)
    for lab in ("unweighted", "moderate", "balanced", "undersampled", "prior"):
        ax.scatter([], [], color="#52514e", marker=WEIGHT_MARKER[lab], label=f"weighting: {lab}")
    ax.set_xscale("log")
    ax.set(xlabel="Mean fit time per fold (s, log scale; single thread, under parallel load)",
           ylabel="Pooled out-of-fold AP")
    ax.set_title("E1 cost versus average precision", fontsize=10)
    ax.legend(fontsize=7.5, frameon=False, ncol=2, loc="center left", bbox_to_anchor=(1, 0.5))
    fig.tight_layout()
    fig.savefig(FIGS / "e1_time_vs_ap.png", dpi=150, bbox_inches="tight")
    plt.close(fig)


def e1(workers):
    """E1 exploratory screen: the 16 approved variants on the primary feature set ('all'), grouped 5-fold CV on the
    training rows; plus the USPSTF proxy comparator (not fitted). Sensitivities: survey-weighted metrics (training
    stays unweighted) and the same screen without the 2020 survey year (COVID-era year, mostly telephone)."""
    t_start = perf_counter()
    watch = MemWatch()
    watch.start()
    X, y, meta = load()
    assert (meta["split"] == "train").all(), "test rows must never enter E1"
    cols = feature_sets(X)["all"]
    assert len(cols) == 37 and not set(cols) & set(CONFIG["excluded_from_primary"])
    Xa, w = X[cols].to_numpy(), meta["pooled_weight"].to_numpy()
    rule = uspstf_proxy(meta)
    variants = [tuple(v) for v in CONFIG["e1_variants"]]

    comps, all_folds, timings = [], [], {}
    for analysis, rows in {"primary": np.ones(len(y), bool), "no2020": (meta["year"] != 2020).to_numpy()}.items():
        idx = np.flatnonzero(rows)
        ya, wa = y[idx], w[idx]
        folds = outer_folds(ya, meta["participant"].iloc[idx])
        t = perf_counter()
        oof, folds_df = cross_val_oof(variants, Xa[idx], ya, folds, workers, w=wa)
        timings[analysis] = round(perf_counter() - t, 1)

        # comparator: the same rule applied to each validation fold (nothing is fitted)
        oof[RULE] = rule[idx].astype(float)
        rule_rows = []
        for k, (_, va) in enumerate(folds):
            rule_rows.append({"variant": RULE, "model": "uspstf_proxy", "power": np.nan, "fold": k, "n_val": len(va),
                              "positives": int(ya[va].sum()), "fit_s": 0.0, "predict_s": 0.0, "error": "",
                              "warnings": "", **ranking_metrics(ya[va], rule[idx][va]),
                              **{f"{m}_w": x for m, x in ranking_metrics(ya[va], rule[idx][va], wa[va]).items()},
                              **{f"rule_{m}": x for m, x in threshold_metrics(ya[va], rule[idx][va]).items()}})
        folds_df = pd.concat([folds_df, pd.DataFrame(rule_rows)], ignore_index=True)
        comp = _summarise(folds_df, ya, oof, wa)
        rm = threshold_metrics(ya, rule[idx])
        comp.loc[comp["variant"] == RULE, ["rule_flagged_pct", "rule_recall", "rule_precision"]] = \
            [rm["flagged_pct"], rm["recall"], rm["precision"]]

        fold_of = np.empty(len(idx), int)
        for k, (_, va) in enumerate(folds):
            fold_of[va] = k
        out = meta.loc[idx, ["person_id", "year", "pooled_weight"]].assign(fold=fold_of, y=ya)
        out = pd.concat([out.reset_index(drop=True), pd.DataFrame(oof)], axis=1)
        out.to_csv(OUT / f"oof_predictions{'' if analysis == 'primary' else '_no2020'}.csv.gz", index=False)

        if analysis == "primary":     # bootstrap CIs and paired differences vs the best variant
            ok = comp.loc[comp["folds_failed"] == 0, "variant"].tolist()
            boot = bootstrap_ap(ya, {v: oof[v] for v in ok}, CONFIG["bootstrap"], workers)
            best = comp.loc[comp["variant"].isin(ok) & (comp["model"] != "uspstf_proxy")] \
                       .sort_values("ap_pooled").iloc[-1]["variant"]
            for v in ok:
                d = boot[best] - boot[v]
                comp.loc[comp["variant"] == v, ["ap_boot_lo", "ap_boot_hi", "ap_diff_vs_best", "diff_lo", "diff_hi",
                                                "share_resamples_ge_best"]] = \
                    [boot[v].quantile(0.025), boot[v].quantile(0.975), d.mean(), d.quantile(0.025),
                     d.quantile(0.975), float((boot[v] >= boot[best]).mean())]
            comp["best_variant"] = best
            _figures(ya, oof, comp, folds_df, rule[idx])

        comp.insert(0, "analysis", analysis)
        comp.insert(2, "n_rows", len(idx))
        comp.insert(3, "n_cases", int(ya.sum()))
        folds_df.insert(0, "analysis", analysis)
        comps.append(comp)
        all_folds.append(folds_df)
        log.info(f"E1 {analysis}: {len(idx):,} rows, {ya.sum()} cases, {len(variants) * len(folds)} fits in "
                 f"{timings[analysis]} s")

    comp = pd.concat(comps, ignore_index=True)
    comp = comp.sort_values(["analysis", "ap_pooled"], ascending=[False, False])
    folds_df = pd.concat(all_folds, ignore_index=True)
    comp.to_csv(OUT / "model_comparison.csv", index=False)
    folds_df.to_csv(OUT / "e1_fold_metrics.csv", index=False)
    folds_df[["analysis", "variant", "fold", "n_val", "fit_s", "predict_s"]].to_csv(OUT / "timings.csv", index=False)
    peak = watch.stop()
    write_config("e1", {"feature_set": "all", "n_features": len(cols), "variants": [variant_id(*v) for v in variants],
                        "comparator": RULE, "analyses": {"primary": "all training rows",
                                                         "no2020": "training rows without survey year 2020 "
                                                                   "(sensitivity: COVID-era year), own grouped folds"},
                        "workers": workers, "wall_s": round(perf_counter() - t_start, 1), "cv_wall_s": timings,
                        "peak_system_ram_gb_above_start": peak, "bootstrap": CONFIG["bootstrap"],
                        "uncertainty": "fold mean/SD; stratified bootstrap of pooled OOF rows (fold models fixed, PSU "
                                       "clustering ignored -> too narrow); paired differences vs the best variant on "
                                       "the same resamples. Exploratory screen: not a final model comparison."})
    show = ["analysis", "variant", "ap_fold_mean", "ap_fold_sd", "ap_pooled", "ap_boot_lo", "ap_boot_hi",
            "roc_auc_pooled", "ap_pooled_w", "fit_s_mean", "folds_failed"]
    log.info("\n" + comp[show].round(4).to_string(index=False))
    log.info(f"E1 done in {perf_counter() - t_start:.0f} s; peak system RAM +{peak} GB; outputs in {OUT}")


# ---------------------------------------------------------------- E2: nested CV of the shortlist
# Prespecified before any E2 fit and recorded in experiment_config.json["e2"]["plan"]; never edited after results.
# 20 random draws per model (the approved budget): with 20 independent draws, the chance that at least one lands in
# the best 15% of the space is 1 - 0.85^20 = 96%.
_C = loguniform(1e-3, 1e2)
SEARCH_SPACES = {
    "logreg": [  # the valid l1_ratio / solver pairs of scikit-learn 1.9 ('penalty' is deprecated there)
        {"solver": ["lbfgs"], "l1_ratio": [0.0], "C": _C, "power": [0, 0.5, 1]},                   # L2
        {"solver": ["liblinear"], "l1_ratio": [1.0], "C": _C, "power": [0, 0.5, 1]},               # L1
        {"solver": ["saga"], "l1_ratio": [0.25, 0.5, 0.75], "C": _C, "power": [0, 0.5, 1]},        # elastic net
    ],
    # imbalance is handled by its own 1:1 undersampling, so no class-weight power; 40 combinations, 20 drawn
    "brf": {"n_estimators": [300, 600], "min_samples_leaf": [1, 2, 5, 10, 20], "max_features": ["sqrt", 0.2, 0.35, 0.5]},
    "xgb": {"max_depth": [2, 3, 4, 5, 6], "learning_rate": loguniform(0.01, 0.2), "n_estimators": [200, 400, 800],
            "min_child_weight": [1, 5, 10, 20], "subsample": uniform(0.6, 0.4), "colsample_bytree": uniform(0.5, 0.5),
            "reg_lambda": loguniform(0.1, 10), "reg_alpha": [0, 0.1, 1], "power": [0, 0.5, 1]},
}
SEARCH_SPACE_TEXT = {
    "logreg": "one of 3 penalty/solver pairs, each drawn with prob. 1/3: L2 (l1_ratio 0, lbfgs), L1 (l1_ratio 1, "
              "liblinear), elastic net (l1_ratio 0.25/0.5/0.75, saga); C log-uniform [1e-3, 1e2]; power {0, 0.5, 1}; "
              "StandardScaler + median imputer in the pipeline; max_iter 5000",
    "brf": "n_estimators {300, 600}; min_samples_leaf {1, 2, 5, 10, 20}; max_features {sqrt, 0.2, 0.35, 0.5}; 20 of "
           "the 40 combinations drawn without replacement; sampling_strategy all, replacement True, bootstrap False",
    "xgb": "max_depth {2..6}; learning_rate log-uniform [0.01, 0.2]; n_estimators {200, 400, 800}; min_child_weight "
           "{1, 5, 10, 20}; subsample U[0.6, 1]; colsample_bytree U[0.5, 1]; reg_lambda log-uniform [0.1, 10]; "
           "reg_alpha {0, 0.1, 1}; scale_pos_weight power {0, 0.5, 1}; tree_method hist, CPU",
}
SHORTLIST = ["logreg", "brf", "xgb"]
E1_DEFAULT = {"logreg": "logreg:unweighted", "brf": "brf:undersampled", "xgb": "xgb:unweighted"}


def e2_configs(seed=RANDOM_STATE):
    """The 20 configurations per model, drawn once (the same for every outer fold)."""
    py = lambda v: v.item() if isinstance(v, np.generic) else v  # noqa: E731
    return {m: [{k: py(v) for k, v in sorted(c.items())}
                for c in ParameterSampler(SEARCH_SPACES[m], CONFIG["n_iter"], random_state=seed)] for m in SHORTLIST}


def select_configs(tuning):
    """Selection rule (prespecified): per model and outer fold, the configuration with the highest mean AP over its
    3 inner validation folds; configurations with a failed inner fold are not eligible; ties -> lower config id.
    Uses ONLY the inner-CV table."""
    ok = tuning[tuning["inner_failed"] == 0].sort_values(["model", "outer_fold", "inner_ap_mean", "config"],
                                                         ascending=[True, True, False, True])
    return ok.groupby(["model", "outer_fold"])["config"].first().to_dict()


def _e2_figure(outer_df):
    FIGS.mkdir(parents=True, exist_ok=True)
    e1 = pd.read_csv(OUT / "e1_fold_metrics.csv") if (OUT / "e1_fold_metrics.csv").exists() else None
    fig, ax = plt.subplots(figsize=(7, 3.8))
    for i, m in enumerate(SHORTLIST):
        g = outer_df[outer_df["model"] == m]
        c = FAMILY_COLOR[m]
        ax.scatter(g["ap"], np.full(len(g), i), s=30, color=c, zorder=3, label="E2 tuned (outer fold)" if i == 0 else None)
        ax.plot(g["ap"].mean(), i, "|", ms=18, mew=2.5, color=c)
        if e1 is not None:
            d = e1[(e1["analysis"] == "primary") & (e1["variant"] == E1_DEFAULT[m])]
            ax.scatter(d["ap"], np.full(len(d), i - 0.25), s=26, facecolors="none", edgecolors=c,
                       label="E1 default (same folds)" if i == 0 else None)
    prev = outer_df["prevalence"].mean()
    ax.axvline(prev, color=FAMILY_COLOR["dummy"], ls="--", lw=1.2)
    ax.text(prev, -0.6, " prevalence", color="#52514e", fontsize=8)
    ax.set_yticks(range(len(SHORTLIST)), SHORTLIST)
    ax.set_ylim(-0.8, len(SHORTLIST) - 0.5)
    ax.set(xlabel="Outer-fold average precision (dots = folds, bar = mean of tuned)")
    ax.set_title("E2 nested CV: outer-fold AP of the tuned models (training rows)", fontsize=10)
    ax.legend(fontsize=8, frameon=False, loc="lower right")
    fig.tight_layout()
    fig.savefig(FIGS / "e2_outer_ap.png", dpi=150)
    plt.close(fig)


def e2(workers):
    """E2 nested CV of the shortlist on the primary feature set. Outer: the 5 grouped folds of E1. Inner: 3 grouped
    folds built from each outer-training part only. Selection: select_configs on inner AP. One refit per outer fold on
    the whole outer-training part, scored once on its outer-validation part."""
    t_start = perf_counter()
    watch = MemWatch()
    watch.start()
    seed = CONFIG["seed"]
    X, y, meta = load()
    assert (meta["split"] == "train").all(), "test rows must never enter E2"
    cols = feature_sets(X)["all"]
    assert len(cols) == 37 and not set(cols) & set(CONFIG["excluded_from_primary"])
    Xa, w, groups = X[cols].to_numpy(), meta["pooled_weight"].to_numpy(), meta["participant"].to_numpy()
    rule = uspstf_proxy(meta)
    configs = e2_configs(seed)

    # folds + nesting checks
    outer = outer_folds(y, meta["participant"])
    inner = {}
    for k, (tr, va) in enumerate(outer):
        assert not set(groups[tr]) & set(groups[va]), "participant crosses an outer fold"
        sub = outer_folds(y[tr], meta["participant"].iloc[tr], n_splits=CONFIG["inner_splits"])   # outer-train only
        inner[k] = [(tr[a], tr[b]) for a, b in sub]
        inner_val = np.concatenate([b for _, b in inner[k]])
        assert len(inner_val) == len(tr) and set(inner_val) == set(tr), "inner folds must partition outer-train"
        for a, b in inner[k]:
            assert set(a) <= set(tr) and not set(a) & set(va) and not set(b) & set(va), "outer-val row in inner fold"
            assert not set(groups[a]) & set(groups[b]), "participant crosses an inner fold"
    n_fits = {m: len(outer) * (len(configs[m]) * CONFIG["inner_splits"] + 1) for m in SHORTLIST}
    plan = {"search_spaces": SEARCH_SPACE_TEXT, "configs": configs, "selection": select_configs.__doc__.strip(),
            "outer_folds": len(outer), "inner_folds": CONFIG["inner_splits"], "fits": n_fits,
            "fits_total": sum(n_fits.values()), "operating_point": "0.5 (fixed reference only, not selected; "
                                                                   "threshold selection is E3)"}
    write_config("e2", {"status": "planned (written before any E2 fit)", "plan": plan})
    log.info(f"E2 plan: {plan['fits_total']} fits ({n_fits}); nesting checks passed for {len(outer)} outer folds")

    # phase 1: inner search; only outer-training rows are ever passed
    tasks = [(m, k, c, j) for m in SHORTLIST for k in range(len(outer)) for c in range(len(configs[m]))
             for j in range(CONFIG["inner_splits"])]
    t = perf_counter()
    res = Parallel(n_jobs=workers)(delayed(_fit_predict)(m, configs[m][c], Xa, y, *inner[k][j], seed)
                                   for m, k, c, j in tasks)
    t_inner = perf_counter() - t
    rows, preds = [], {}
    for (m, k, c, j), (p, fit_s, _, err, warn) in zip(tasks, res):
        b = inner[k][j][1]
        preds[(m, k, c, j)] = p
        r = {"model": m, "outer_fold": k, "config": c, "inner_fold": j, "fit_s": fit_s, "error": err, "warnings": warn}
        if p is not None:
            r.update(ranking_metrics(y[b], p))
        rows.append(r)
    inner_df = pd.DataFrame(rows)
    tuning = inner_df.groupby(["model", "outer_fold", "config"]).agg(
        inner_ap_mean=("ap", "mean"), inner_ap_sd=("ap", "std"), inner_roc_auc_mean=("roc_auc", "mean"),
        fit_s_total=("fit_s", "sum"), inner_failed=("error", lambda s: int((s != "").sum())),
        errors=("error", lambda s: "; ".join(sorted({x for x in s if x}))),
        warnings=("warnings", lambda s: "; ".join(sorted({x for x in s if x})))).reset_index()
    for j in range(CONFIG["inner_splits"]):
        tuning[f"inner_ap_fold{j}"] = inner_df[inner_df["inner_fold"] == j].set_index(
            ["model", "outer_fold", "config"])["ap"].reindex(pd.MultiIndex.from_frame(
                tuning[["model", "outer_fold", "config"]])).to_numpy()
    tuning["params"] = [json.dumps(configs[m][c]) for m, c in zip(tuning["model"], tuning["config"])]
    chosen = select_configs(tuning)
    tuning["selected"] = [chosen.get((m, k)) == c for m, k, c in zip(tuning["model"], tuning["outer_fold"],
                                                                     tuning["config"])]
    tuning.to_csv(OUT / "tuning_results.csv", index=False)
    assert select_configs(pd.read_csv(OUT / "tuning_results.csv", keep_default_na=False)) == chosen

    # inner predictions of each selected configuration (outer-training rows only), kept for E3; not used here
    inner_oof = []
    for (m, k), c in chosen.items():
        for j, (_, b) in enumerate(inner[k]):
            inner_oof.append(pd.DataFrame({"model": m, "outer_fold": k, "inner_fold": j, "config": c,
                                           "person_id": meta["person_id"].to_numpy()[b], "y": y[b],
                                           "p": preds[(m, k, c, j)]}))
    pd.concat(inner_oof).to_csv(OUT / "inner_oof_e2.csv.gz", index=False)

    # phase 2: one refit per model x outer fold, scored once on the outer-validation rows
    refits = [(m, k) for m in SHORTLIST for k in range(len(outer))]
    t = perf_counter()
    res = Parallel(n_jobs=min(workers, len(refits)))(
        delayed(_fit_predict)(m, configs[m][chosen[(m, k)]], Xa, y, *outer[k], seed) for m, k in refits)
    t_outer = perf_counter() - t
    rows, oof = [], {m: np.full(len(y), np.nan) for m in SHORTLIST}
    for (m, k), (p, fit_s, pred_s, err, warn) in zip(refits, res):
        va = outer[k][1]
        sel = tuning[(tuning["model"] == m) & (tuning["outer_fold"] == k) & tuning["selected"]].iloc[0]
        r = {"model": m, "outer_fold": k, "config": chosen[(m, k)], "params": json.dumps(configs[m][chosen[(m, k)]]),
             "inner_ap_mean_selected": sel["inner_ap_mean"], "n_val": len(va), "positives": int(y[va].sum()),
             "fit_s": fit_s, "predict_s": pred_s, "error": err, "warnings": warn}
        if p is not None:
            oof[m][va] = p
            r.update(ranking_metrics(y[va], p))
            r.update({f"{x}_w": v for x, v in ranking_metrics(y[va], p, w[va]).items()})
            r.update({f"at05_{x}": v for x, v in threshold_metrics(y[va], (p >= 0.5).astype(int)).items()})
        rows.append(r)
    for k, (_, va) in enumerate(outer):     # comparator on the same outer folds (nothing fitted)
        rows.append({"model": "uspstf_proxy", "outer_fold": k, "n_val": len(va), "positives": int(y[va].sum()),
                     "error": "", "warnings": "", **ranking_metrics(y[va], rule[va]),
                     **{f"{x}_w": v for x, v in ranking_metrics(y[va], rule[va], w[va]).items()},
                     **{f"at05_{x}": v for x, v in threshold_metrics(y[va], rule[va]).items()}})
    outer_df = pd.DataFrame(rows)
    outer_df.to_csv(OUT / "e2_outer_folds.csv", index=False)
    fold_of = np.empty(len(y), int)
    for k, (_, va) in enumerate(outer):
        fold_of[va] = k
    pd.DataFrame({"person_id": meta["person_id"], "fold": fold_of, "y": y, "pooled_weight": w, **oof}) \
      .to_csv(OUT / "oof_predictions_e2.csv.gz", index=False)

    # summaries: outer folds first; pooled OOF is secondary
    e1 = pd.read_csv(OUT / "e1_fold_metrics.csv") if (OUT / "e1_fold_metrics.csv").exists() else None
    summ = []
    for m in SHORTLIST + ["uspstf_proxy"]:
        g = outer_df[outer_df["model"] == m]
        r = {"model": m, "folds_failed": int((g["error"] != "").sum()), "outer_ap_mean": g["ap"].mean(),
             "outer_ap_sd": g["ap"].std(ddof=1), "outer_ap_min": g["ap"].min(), "outer_ap_max": g["ap"].max(),
             "outer_roc_auc_mean": g["roc_auc"].mean(), "outer_roc_auc_sd": g["roc_auc"].std(ddof=1),
             "outer_ap_w_mean": g["ap_w"].mean(), "outer_ap_w_sd": g["ap_w"].std(ddof=1),
             "prevalence_mean": g["prevalence"].mean()}
        if m in SHORTLIST:
            r.update({"inner_ap_selected_mean": g["inner_ap_mean_selected"].mean(),
                      "distinct_configs_selected": g["config"].nunique(),
                      "pooled_oof_ap_secondary": average_precision_score(y, oof[m]),
                      "pooled_oof_roc_auc_secondary": roc_auc_score(y, oof[m]),
                      "pooled_oof_ap_w_secondary": average_precision_score(y, oof[m], sample_weight=w),
                      "refit_fit_s_mean": g["fit_s"].mean(),
                      "tuning_cpu_s": tuning.loc[tuning["model"] == m, "fit_s_total"].sum()})
            if e1 is not None:
                d = e1[(e1["analysis"] == "primary") & (e1["variant"] == E1_DEFAULT[m])]
                r.update({"e1_default_ap_mean": d["ap"].mean(), "e1_default_ap_sd": d["ap"].std(ddof=1)})
        summ.append(r)
    summ = pd.DataFrame(summ)
    summ.to_csv(OUT / "e2_model_summary.csv", index=False)
    pairs = []
    for i, a in enumerate(SHORTLIST):
        for b in SHORTLIST[i + 1:]:
            d = (outer_df[outer_df["model"] == a].set_index("outer_fold")["ap"]
                 - outer_df[outer_df["model"] == b].set_index("outer_fold")["ap"])
            pairs.append({"a": a, "b": b, "ap_diff_by_fold": d.round(4).tolist(), "mean_diff": d.mean(),
                          "sd_diff": d.std(ddof=1), "folds_a_higher": int((d > 0).sum())})
    pd.DataFrame(pairs).to_csv(OUT / "e2_pairwise.csv", index=False)
    _e2_figure(outer_df[outer_df["model"].isin(SHORTLIST)])

    peak = watch.stop()
    n_warn = int((tuning["warnings"] != "").sum())
    write_config("e2", {"status": "done", "plan": plan, "wall_s": round(perf_counter() - t_start, 1),
                        "inner_search_wall_s": round(t_inner, 1), "outer_refit_wall_s": round(t_outer, 1),
                        "fits_run": len(tasks) + len(refits), "workers": workers,
                        "peak_system_ram_gb_above_start": peak,
                        "failed_inner_fits": int((inner_df["error"] != "").sum()),
                        "configs_with_warnings": n_warn,
                        "limitations": "the 3 families were shortlisted from E1 on the same training rows, so the "
                                       "outer-fold estimates keep that family-selection optimism; nested CV removes "
                                       "only the optimism of tuning within each family. Not an unbiased estimate "
                                       "of generalization."})
    log.info("\n" + summ.round(4).to_string(index=False))
    log.info("\n" + outer_df[["model", "outer_fold", "config", "inner_ap_mean_selected", "ap", "roc_auc", "ap_w"]]
             .round(4).to_string(index=False))
    log.info(f"E2 done: {len(tasks) + len(refits)} fits in {perf_counter() - t_start:.0f} s "
             f"(inner {t_inner:.0f} s, refits {t_outer:.0f} s); peak system RAM +{peak} GB; "
             f"{int((inner_df['error'] != '').sum())} failed inner fits; {n_warn} configs with warnings")


# ---------------------------------------------------------------- E3: decision thresholds
RECALL_TARGET = 0.60      # fixed before E3 ran: about the USPSTF proxy's training recall (0.61)
E3_CORRECTION = {"model": "logreg", "outer_fold": 2, "original_config": 18, "policy_config": 12,
                 "why": "config 18 (saga elastic net) raised ConvergenceWarning in its inner fits; under the "
                        "convergence policy (no error and no ConvergenceWarning in any inner fit) it is ineligible, "
                        "and the best eligible configuration by mean inner AP is config 12"}


def pick_thresholds(y, p):
    """Thresholds from TRAINING-side (inner out-of-fold) predictions only. Flag = score >= threshold.
    max_f1: highest inner F1, ties -> the higher threshold; recall target: the highest threshold with inner
    recall >= RECALL_TARGET."""
    prec, rec, thr = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]                     # precision/recall at each threshold
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(prec), where=(prec + rec) > 0)
    t_f1 = thr[np.isclose(f1, f1.max(), rtol=0, atol=1e-12)].max()
    t_rec = thr[rec >= RECALL_TARGET].max()
    return {"fixed_0.5": 0.5, "max_f1": float(t_f1), f"recall_{RECALL_TARGET:.2f}": float(t_rec)}


def e3(workers):
    """E3: per model and outer fold, choose thresholds on the saved inner out-of-fold predictions of that fold's
    selected configuration (outer-training rows only), apply them once to the saved outer-validation predictions.
    The only fits: LR outer fold 2 under the convergence policy (config 12: 3 inner fits + 1 refit). E1/E2 files
    are read, never written."""
    t_start = perf_counter()
    seed = CONFIG["seed"]
    X, y, meta = load()
    assert (meta["split"] == "train").all(), "test rows must never enter E3"
    cols = feature_sets(X)["all"]
    Xa, w, pid = X[cols].to_numpy(), meta["pooled_weight"].to_numpy(), meta["person_id"].to_numpy()
    outer = outer_folds(y, meta["participant"])
    inner_saved = pd.read_csv(OUT / "inner_oof_e2.csv.gz")
    oof_saved = pd.read_csv(OUT / "oof_predictions_e2.csv.gz")
    tuning = pd.read_csv(OUT / "tuning_results.csv", keep_default_na=False)
    e2_outer = pd.read_csv(OUT / "e2_outer_folds.csv", keep_default_na=False)
    assert (oof_saved["person_id"].to_numpy() == pid).all() and (oof_saved["y"].to_numpy() == y).all()
    for k, (_, va) in enumerate(outer):
        assert (oof_saved["fold"].to_numpy()[va] == k).all(), "saved outer folds differ from the rebuilt ones"

    # ---- convergence correction: LR outer fold 2, config 12 on the SAME inner folds as E2
    cc = E3_CORRECTION
    k, c_new = cc["outer_fold"], cc["policy_config"]
    tr, va = outer[k]
    inner_k = [(tr[a], tr[b]) for a, b in outer_folds(y[tr], meta["participant"].iloc[tr],
                                                      n_splits=CONFIG["inner_splits"])]
    saved_k = inner_saved[(inner_saved["model"] == "logreg") & (inner_saved["outer_fold"] == k)].set_index("person_id")
    for j, (_, b) in enumerate(inner_k):
        assert (saved_k.loc[pid[b], "inner_fold"].to_numpy() == j).all(), "inner folds differ from E2"
    params = e2_configs(seed)["logreg"][c_new]
    trow = tuning[(tuning["model"] == "logreg") & (tuning["outer_fold"].astype(int) == k)
                  & (tuning["config"].astype(int) == c_new)].iloc[0]
    assert json.loads(trow["params"]) == params and trow["warnings"] == "" and int(trow["inner_failed"]) == 0
    fits = Parallel(n_jobs=min(workers, 4))(delayed(_fit_predict)("logreg", params, Xa, y, a, b, seed)
                                           for a, b in inner_k + [(tr, va)])
    errors = [f[3] for f in fits if f[3]]
    fit_warnings = sorted({f[4] for f in fits if f[4]})
    assert not errors, f"correction fits failed: {errors}"
    p_inner_new = np.full(len(y), np.nan)
    for j, ((_, b), f) in enumerate(zip(inner_k, fits[:3])):
        p_inner_new[b] = f[0]
        assert np.isclose(average_precision_score(y[b], f[0]), float(trow[f"inner_ap_fold{j}"])), \
            "regenerated inner predictions do not reproduce E2's inner AP for config 12"
    p_outer_new = fits[3][0]
    pd.DataFrame({"model": "logreg", "outer_fold": k, "inner_fold": [j for j, (_, b) in enumerate(inner_k) for _ in b],
                  "config": c_new, "person_id": np.concatenate([pid[b] for _, b in inner_k]),
                  "y": np.concatenate([y[b] for _, b in inner_k]),
                  "p": np.concatenate([p_inner_new[b] for _, b in inner_k])}) \
      .to_csv(OUT / "inner_oof_e3_logreg_fold2_config12.csv.gz", index=False)
    pd.DataFrame({"person_id": pid[va], "fold": k, "y": y[va], "pooled_weight": w[va], "logreg": p_outer_new}) \
      .to_csv(OUT / "oof_predictions_e3_logreg_fold2_config12.csv.gz", index=False)
    old = e2_outer[(e2_outer["model"] == "logreg") & (e2_outer["outer_fold"].astype(int) == k)].iloc[0]
    corr = pd.DataFrame([
        {"version": "original_e2 (sensitivity)", "config": cc["original_config"], "params": old["params"],
         "inner_ap_mean": float(old["inner_ap_mean_selected"]),
         "inner_convergence_warnings": "yes (ConvergenceWarning in >= 1 inner fit)",
         "refit_warnings": old["warnings"] or "none", "outer_ap": float(old["ap"]), "outer_roc_auc": float(old["roc_auc"]),
         "outer_ap_w": float(old["ap_w"])},
        {"version": "convergence_policy (primary)", "config": c_new, "params": json.dumps(params),
         "inner_ap_mean": float(trow["inner_ap_mean"]), "inner_convergence_warnings": "none",
         "refit_warnings": fits[3][4] or "none", "outer_ap": average_precision_score(y[va], p_outer_new),
         "outer_roc_auc": roc_auc_score(y[va], p_outer_new),
         "outer_ap_w": average_precision_score(y[va], p_outer_new, sample_weight=w[va])}])
    corr.insert(0, "why", cc["why"])
    corr.to_csv(OUT / "e3_convergence_correction.csv", index=False)

    # ---- score sources per (model, version, fold): (inner rows, inner scores, outer-validation scores)
    sources = []
    for m in SHORTLIST:
        for kk, (trk, vak) in enumerate(outer):
            g = inner_saved[(inner_saved["model"] == m) & (inner_saved["outer_fold"] == kk)]
            orig = (g["person_id"].to_numpy(), g["y"].to_numpy(), g["p"].to_numpy(), oof_saved[m].to_numpy()[vak],
                    int(g["config"].iloc[0]))
            if m == "logreg" and kk == k:
                sources.append((m, "primary", kk, (pid[np.concatenate([b for _, b in inner_k])],
                                                   np.concatenate([y[b] for _, b in inner_k]),
                                                   np.concatenate([p_inner_new[b] for _, b in inner_k]),
                                                   p_outer_new, c_new)))
                sources.append((m, "original_e2_config18", kk, orig))
            else:
                sources.append((m, "primary", kk, orig))

    rows, thr_rows = [], []
    for m, version, kk, (ids, yi, pi_, po, config) in sources:
        vak = outer[kk][1]
        assert set(ids) == set(pid[outer[kk][0]]) and not set(ids) & set(pid[vak]), "inner rows must be outer-train"
        assert np.isfinite(pi_).all() and np.isfinite(po).all() and len(po) == len(vak)
        for op, t in pick_thresholds(yi, pi_).items():          # selection: inner (training) labels only
            inn = threshold_metrics(yi, (pi_ >= t).astype(int))
            thr_rows.append({"model": m, "version": version, "outer_fold": kk, "config": config,
                             "operating_point": op, "threshold": t, "inner_rows": len(yi), "inner_cases": int(yi.sum()),
                             **{f"inner_{x}": inn[x] for x in ("flagged_pct", "precision", "recall", "f1")}})
            flag = (po >= t).astype(int)                         # evaluation: applied once to outer validation
            out = threshold_metrics(y[vak], flag)
            ow = threshold_metrics(y[vak], flag, w[vak])
            rows.append({"model": m, "version": version, "outer_fold": kk, "config": config, "operating_point": op,
                         "threshold": t, "n_val": len(vak), "cases": int(y[vak].sum()), **out,
                         "precision_w": ow["precision"], "recall_w": ow["recall"], "flagged_pct_w": ow["flagged_pct"]})
    for kk, (_, vak) in enumerate(outer):                        # comparator: fixed rule, nothing selected
        rule = uspstf_proxy(meta)[vak]
        out, ow = threshold_metrics(y[vak], rule), threshold_metrics(y[vak], rule, w[vak])
        rows.append({"model": "uspstf_proxy", "version": "fixed_rule", "outer_fold": kk, "operating_point": "rule",
                     "n_val": len(vak), "cases": int(y[vak].sum()), **out, "precision_w": ow["precision"],
                     "recall_w": ow["recall"], "flagged_pct_w": ow["flagged_pct"]})
    folds_df = pd.DataFrame(rows)
    thr_df = pd.DataFrame(thr_rows)

    # regression check: fixed 0.5 reproduces E2's saved metrics wherever the configuration is unchanged
    for r in folds_df[(folds_df["operating_point"] == "fixed_0.5")].itertuples():
        if r.model == "logreg" and r.outer_fold == k and r.version == "primary":
            continue
        e = e2_outer[(e2_outer["model"] == r.model) & (e2_outer["outer_fold"].astype(int) == r.outer_fold)].iloc[0]
        assert [int(float(e[f"at05_{x}"])) for x in ("tp", "fp", "fn", "tn")] == [r.tp, r.fp, r.fn, r.tn], r

    # summaries: fold mean +- SD (precision undefined when nothing is flagged: counted, not filled), summed counts
    def summarise(df, label):
        out = []
        for (m, op), g in df.groupby(["model", "operating_point"], sort=False):
            tp, fp, fn, tn = (int(g[x].sum()) for x in ("tp", "fp", "fn", "tn"))
            r = {"model": m, "set": label, "operating_point": op, "folds": len(g),
                 "threshold_min": g["threshold"].min(), "threshold_max": g["threshold"].max(),
                 "folds_flagging_nobody": int((g["tp"] + g["fp"] == 0).sum())}
            for x in ("flagged_pct", "precision", "recall", "f1", "specificity", "precision_w", "recall_w"):
                r[f"{x}_mean"], r[f"{x}_sd"] = g[x].mean(), g[x].std(ddof=1)
            r.update({"tp_sum": tp, "fp_sum": fp, "fn_sum": fn, "tn_sum": tn,
                      "summed_precision": tp / (tp + fp) if tp + fp else np.nan, "summed_recall": tp / (tp + fn)})
            out.append(r)
        return out
    primary = folds_df[folds_df["version"].isin(["primary", "fixed_rule"])]
    original = pd.concat([folds_df[(folds_df["model"] == "logreg") & (folds_df["version"] == "primary")
                                   & (folds_df["outer_fold"] != k)],
                          folds_df[folds_df["version"] == "original_e2_config18"]])
    summary = pd.DataFrame(summarise(primary, "primary") + summarise(original, "sensitivity: LR original E2 (fold 2 "
                                                                              "= config 18, non-converged inner fits)"))
    assert all(g["n_val"].sum() == len(y) for _, g in primary.groupby(["model", "operating_point"])), \
        "each primary model x operating point must cover every training row exactly once"

    folds_df.to_csv(OUT / "e3_fold_metrics.csv", index=False)
    thr_df.to_csv(OUT / "thresholds.csv", index=False)
    summary.to_csv(OUT / "e3_summary.csv", index=False)
    write_config("e3", {
        "status": "done", "recall_target": RECALL_TARGET,
        "rules": {"fixed_0.5": "flag if score >= 0.5", "max_f1": pick_thresholds.__doc__.strip(),
                  "selection_data": "pooled inner out-of-fold predictions of each fold's selected configuration "
                                    "(outer-training rows only); thresholds applied once to that fold's saved "
                                    "outer-validation predictions; scores never pooled across outer folds"},
        "convergence_correction": cc | {"new_fits": 4, "new_fit_warnings": fit_warnings or "none",
                                        "inner_ap_reproduced": True},
        "outputs": ["thresholds.csv", "e3_fold_metrics.csv", "e3_summary.csv", "e3_convergence_correction.csv",
                    "inner_oof_e3_logreg_fold2_config12.csv.gz", "oof_predictions_e3_logreg_fold2_config12.csv.gz"],
        "wall_s": round(perf_counter() - t_start, 1),
        "limitations": "thresholds are chosen on inner predictions of a configuration that was itself selected on "
                       "those predictions (slight optimism in inner values; outer evaluation unaffected); about 92 "
                       "cases per outer fold; weighted precision/recall are a sensitivity, not design-based"})
    show = ["model", "set", "operating_point", "flagged_pct_mean", "precision_mean", "precision_sd", "recall_mean",
            "recall_sd", "f1_mean", "specificity_mean", "folds_flagging_nobody"]
    log.info("\n" + corr.drop(columns=["why", "params"]).round(4).to_string(index=False))
    log.info("\n" + summary[show].round(4).to_string(index=False))
    log.info(f"E3 done in {perf_counter() - t_start:.0f} s; 4 new fits (LR fold 2 config 12); "
             f"fit warnings: {fit_warnings or 'none'}")


E3_MODEL_NAME = {"logreg": "Logistic Regression", "brf": "Balanced Random Forest", "xgb": "XGBoost"}
E3_OP_NAME = {"fixed_0.5": ("fixed05", "threshold 0.5"),
              "max_f1": ("f1", "threshold at max inner-training F1"),
              f"recall_{RECALL_TARGET:.2f}": (f"recall{100 * RECALL_TARGET:.0f}",
                                              f"threshold for inner-training recall >= {100 * RECALL_TARGET:.0f}%")}


def _cm_panel(ax, tn, fp, fn, tp, title):
    """Counts in cells; shading = share of the actual class (row %), so the rare positive row stays visible."""
    cm = np.array([[tn, fp], [fn, tp]])
    share = cm / cm.sum(axis=1, keepdims=True)
    im = ax.imshow(share, cmap="Blues", vmin=0, vmax=1)
    for i, j in np.ndindex(2, 2):
        ax.text(j, i, f"{['TN', 'FP', 'FN', 'TP'][2 * i + j]}\n{cm[i, j]:,}\n({100 * share[i, j]:.1f}% of row)",
                ha="center", va="center", fontsize=9, color="white" if share[i, j] > 0.55 else "#0b0b0b")
    ax.set_xticks([0, 1], ["Negative (0)", "Positive (1)"])
    ax.set_yticks([0, 1], ["Negative (0)", "Positive (1)"])
    ax.set(xlabel="Predicted class", ylabel="Actual class")
    ax.grid(False)
    ax.set_title(title, fontsize=9.5)
    return im


def e3_confusion(workers=None):
    """Confusion matrices of E3 on OUTER-VALIDATION predictions only. Per model, operating point and outer fold,
    that fold's own threshold (thresholds.csv, chosen on inner predictions) is applied to that fold's saved outer
    scores; only the resulting counts are summed over folds (scores are never pooled). Reads saved E2/E3 files,
    loads no data, fits nothing, never touches the test set."""
    oof = pd.read_csv(OUT / "oof_predictions_e2.csv.gz")
    corr = pd.read_csv(OUT / "oof_predictions_e3_logreg_fold2_config12.csv.gz")
    thr = pd.read_csv(OUT / "thresholds.csv")
    fm = pd.read_csv(OUT / "e3_fold_metrics.csv")
    summ = pd.read_csv(OUT / "e3_summary.csv")
    k = E3_CORRECTION["outer_fold"]
    rows = []
    for t in thr[thr["version"] == "primary"].itertuples():
        g = oof[oof["fold"] == t.outer_fold]
        p = g[t.model].to_numpy()
        if t.model == "logreg" and t.outer_fold == k:              # primary LR fold 2 = convergence-policy config 12
            assert (corr["person_id"].to_numpy() == g["person_id"].to_numpy()).all()
            p = corr["logreg"].to_numpy()
        tn, fp, fn, tp = confusion_matrix(g["y"], (p >= t.threshold).astype(int), labels=[0, 1]).ravel()
        rows.append({"model": t.model, "operating_point": t.operating_point, "outer_fold": t.outer_fold,
                     "threshold": t.threshold, "tn": tn, "fp": fp, "fn": fn, "tp": tp, "n": tn + fp + fn + tp})
    folds = pd.DataFrame(rows)
    # recomputed counts must equal E3's saved fold metrics exactly
    chk = folds.merge(fm[fm["version"] == "primary"], on=["model", "operating_point", "outer_fold"], suffixes=("", "_e3"))
    assert len(chk) == len(folds) == 45
    for x in ("tn", "fp", "fn", "tp"):
        assert (chk[x] == chk[f"{x}_e3"]).all(), f"{x} differs from e3_fold_metrics.csv"
    assert (folds["n"] == chk["n_val"]).all()

    summed = folds.groupby(["model", "operating_point"], sort=False)[["tn", "fp", "fn", "tp", "n"]].sum().reset_index()
    n_total = len(oof)
    assert n_total == 111_565 and (summed["n"] == n_total).all(), "every summed matrix must cover all outer rows"
    s = summed.merge(summ[summ["set"] == "primary"], on=["model", "operating_point"])
    assert len(s) == 9
    for x in ("tn", "fp", "fn", "tp"):
        assert (s[x] == s[f"{x}_sum"]).all(), f"summed {x} differs from e3_summary.csv"
    assert np.allclose(s["tp"] / (s["tp"] + s["fn"]), s["summed_recall"])
    flagged = s["tp"] + s["fp"]
    assert np.allclose((s["tp"] / flagged.where(flagged > 0)).fillna(-1), s["summed_precision"].fillna(-1))

    out = pd.concat([summed.assign(outer_fold="all (summed)", threshold=np.nan), folds])
    out["recall"] = out["tp"] / (out["tp"] + out["fn"])
    out["precision"] = out["tp"] / (out["tp"] + out["fp"]).where(out["tp"] + out["fp"] > 0)
    out["specificity"] = out["tn"] / (out["tn"] + out["fp"])
    out = out[["model", "operating_point", "outer_fold", "threshold", "tn", "fp", "fn", "tp", "n",
               "recall", "precision", "specificity"]]
    out.to_csv(OUT / "e3_confusion_matrices.csv", index=False)

    FIGS.mkdir(parents=True, exist_ok=True)
    for r in summed.itertuples():
        mname, (slug, opname) = E3_MODEL_NAME[r.model], E3_OP_NAME[r.operating_point]
        fig, ax = plt.subplots(figsize=(5.4, 4.6))
        im = _cm_panel(ax, r.tn, r.fp, r.fn, r.tp,
                       f"E3 {mname}\n{opname}\nOuter-validation counts summed over 5 folds (per-fold "
                       f"thresholds)\nn = {r.n:,}, positives = {r.tp + r.fn}")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Share of actual class")
        fig.tight_layout()
        fig.savefig(FIGS / f"e3_{r.model}_{slug}_confusion_matrix.png", dpi=300, bbox_inches="tight")
        plt.close(fig)

        g = folds[(folds["model"] == r.model) & (folds["operating_point"] == r.operating_point)]
        fig, axes = plt.subplots(1, 5, figsize=(22, 4.4))
        for ax, f in zip(axes, g.itertuples()):
            _cm_panel(ax, f.tn, f.fp, f.fn, f.tp, f"Outer fold {f.outer_fold}: threshold {f.threshold:.4g}\n"
                                                  f"n = {f.n:,}, positives = {f.tp + f.fn}")
        fig.suptitle(f"E3 {mname}: {opname} (outer-validation fold-level confusion matrices; total n = {r.n:,})",
                     fontsize=11)
        fig.tight_layout()
        fig.savefig(FIGS / f"e3_{r.model}_{slug}_confusion_matrix_folds.png", dpi=200)
        plt.close(fig)
    log.info("\n" + out[out["outer_fold"] == "all (summed)"].round(4).to_string(index=False))
    log.info(f"wrote e3_confusion_matrices.csv and {2 * len(summed)} figures; all matrices verified against "
             f"e3_fold_metrics.csv / e3_summary.csv (n = {n_total:,} per summed matrix)")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("command", choices=["smoke", "e1", "e2", "e3", "e3cm"])
    ap.add_argument("--workers", type=int, default=None,
                    help=f"parallel tasks (smoke default 1 = clean per-fit times; e1 default {CONFIG['workers']})")
    args = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s", datefmt="%H:%M:%S",
                        handlers=[logging.StreamHandler(),
                                  logging.FileHandler(OUT / f"modelling_{args.command}.log", mode="w")])
    if args.command == "smoke":
        smoke(args.workers or 1)
    else:
        {"e1": e1, "e2": e2, "e3": e3, "e3cm": e3_confusion}[args.command](args.workers or CONFIG["workers"])


if __name__ == "__main__":
    main()
