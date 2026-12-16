"""The one model pipeline used for cross-validation, the final fit and inference.

    raw answers (DataFrame with the config.CATEGORIES fields + age)
      -> derive: smoking_ever from smoking_status
      -> ColumnTransformer: median imputation of age; one-hot encoding with the FIXED schema categories
         (stable column order; a value outside the schema becomes all zeros)
      -> StandardScaler (logistic regression only)
      -> LogisticRegression (L2, unweighted) or XGBClassifier (E1 default, unweighted)

Everything that is fitted (age median, scaling, coefficients) is fitted on the rows passed to fit() only.
"""

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

from . import config as C

LEVELS = {**C.CATEGORIES, "smoking_ever": ["Never", "Ever", "Unknown"]}
SMOKING_EVER = {"Current": "Ever", "Former": "Ever", "Never": "Never"}


def derive(X):
    """Add smoking_ever (Ever / Never / Unknown) from smoking_status. Module-level so skops can reference it."""
    X = X.copy()
    if "smoking_status" in X:
        X["smoking_ever"] = X["smoking_status"].map(SMOKING_EVER).fillna("Unknown")
    return X


def build(model, feature_set, C_value=1.0, seed=C.SEED):
    cols = C.FEATURE_SETS[feature_set]
    num, cat = [c for c in cols if c == "age"], [c for c in cols if c != "age"]
    prep = ColumnTransformer(
        [
            ("age", SimpleImputer(strategy="median"), num),
            (
                "cat",
                OneHotEncoder(categories=[LEVELS[c] for c in cat], handle_unknown="ignore", sparse_output=False),
                cat,
            ),
        ],
        verbose_feature_names_out=False,
    )
    steps = [("derive", FunctionTransformer(derive)), ("prep", prep)]
    if model == "logreg":
        steps += [
            ("scale", StandardScaler()),
            ("model", LogisticRegression(C=C_value, solver="lbfgs", max_iter=5000, random_state=seed)),
        ]
    elif model == "xgb":
        from xgboost import XGBClassifier  # sensitivity model only; not needed for inference

        steps += [("model", XGBClassifier(**C.XGB_PARAMS, n_jobs=1, random_state=seed))]
    else:
        raise ValueError(model)
    return Pipeline(steps)


def feature_names(pipe):
    """Model-matrix column names in order (stable: fixed by the schema categories)."""
    return list(pipe.named_steps["prep"].get_feature_names_out())


def uspstf_proxy(d):
    """USPSTF-age/ever-smoking proxy (comparator, not a model): age 50-80 and current or former smoker. NOT the
    2021 USPSTF eligibility rule, which also needs >= 20 pack-years and quitting within 15 years (not in NHIS).
    Unknown age or smoking -> not flagged."""
    return (pd.to_numeric(d["age"]).between(50, 80) & d["smoking_status"].isin(["Current", "Former"])).to_numpy(int)


def contributions(pipe, X):
    """Logistic regression only: per model column, coefficient x standardised value (contribution to the log-odds
    relative to the average training adult). Rows of X sum, with the intercept, to the model's logit."""
    Z = pipe[:-1].transform(X)
    lr = pipe.named_steps["model"]
    return pd.DataFrame(Z * lr.coef_[0], columns=feature_names(pipe), index=getattr(X, "index", None)), float(
        lr.intercept_[0]
    )


def logit(p):
    p = np.clip(np.asarray(p, float), 1e-15, 1 - 1e-15)
    return np.log(p / (1 - p))
