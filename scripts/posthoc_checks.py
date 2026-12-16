"""Post hoc checks added after the final evaluation (presentation-readiness audit, 2026-12-03).

    python scripts/posthoc_checks.py      -> results/final_v1/posthoc/

Nothing here fits, selects or changes a model, threshold or setting; it only re-reads saved predictions.
  1. age_band_calibration.csv : primary model, repetition-0 out-of-fold predictions on TRAINING rows only,
     observed vs expected cases and ROC-AUC by age band (subgroup calibration was not pre-specified).
  2. test_slope_ci.json       : row-bootstrap 95% interval of the test calibration slope, from the saved test
     predictions (same resampling as the other test intervals: cases and non-cases separately, model fixed).
"""

import json

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.stats import chi2
from sklearn.metrics import roc_auc_score

from lung_cancer_pipeline import config as C
from lung_cancer_pipeline import data, metrics
from lung_cancer_pipeline.model import logit

OUT = C.RESULTS / "posthoc"
BANDS = [17, 49, 64, 74, 85]
LABELS = ["18-49", "50-64", "65-74", "75-85"]


def slope(y, p):
    return float(sm.GLM(y, sm.add_constant(logit(p)), family=sm.families.Binomial()).fit().params[1])


def age_bands():
    tr = data.load_cohort("train")[["person_id", "age"]]
    o = pd.read_csv(C.RESULTS / "cv" / "oof_all.csv.gz", usecols=["person_id", "y", "logreg_reduced_rep0"])
    o = o.merge(tr, on="person_id", validate="one_to_one")
    o["band"] = pd.cut(o["age"], BANDS, labels=LABELS)
    rows = []
    for b, g in o.groupby("band", observed=True):
        y, p = g["y"].to_numpy(), g["logreg_reduced_rep0"].to_numpy()
        k, e = int(y.sum()), p.sum()
        lo = chi2.ppf(0.025, 2 * k) / 2 if k else 0.0  # exact Poisson interval for the observed count
        hi = chi2.ppf(0.975, 2 * k + 2) / 2
        rows.append(
            {
                "age_band": b,
                "n": len(g),
                "cases": k,
                "expected": e,
                "oe_ratio": k / e,
                "oe_lo": lo / e,
                "oe_hi": hi / e,
                "roc_auc": roc_auc_score(y, p),
            }
        )
    rows.append(
        {
            "age_band": "unknown age",
            "n": int(o["band"].isna().sum()),
            "cases": int(o.loc[o["band"].isna(), "y"].sum()),
            "expected": o.loc[o["band"].isna(), "logreg_reduced_rep0"].sum(),
            "oe_ratio": np.nan,
            "roc_auc": np.nan,
        }
    )
    pd.DataFrame(rows).to_csv(OUT / "age_band_calibration.csv", index=False)


def test_slope():
    t = pd.read_csv(C.RESULTS / "test" / "test_predictions.csv.gz")
    y, out = t["y"].to_numpy(), {}
    for m in ("lr_reduced", "lr_full", "xgb_reduced"):
        p = t[m].to_numpy()
        lo, hi = metrics.bootstrap(y, lambda i: slope(y[i], p[i]), C.BOOTSTRAP, C.SEED)
        out[m] = {"cal_slope": slope(y, p), "row_lo": lo, "row_hi": hi}
    out["note"] = "row bootstrap, cases and non-cases resampled separately, model fixed; computed post hoc"
    (OUT / "test_slope_ci.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    age_bands()
    test_slope()
    print((OUT / "age_band_calibration.csv").read_text(), (OUT / "test_slope_ci.json").read_text())
