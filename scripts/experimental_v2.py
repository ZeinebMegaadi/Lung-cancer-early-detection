"""Exploratory, TRAINING-ROWS-ONLY investigation of final_v1's calibration (2026-12-04) -> results/experimental_v2/.

    python scripts/experimental_v2.py [--workers N]       (about 5 min on 16 cores; needs data/processed/cohort.csv.gz
                                                            and results/final_v1/cv/oof_all.csv.gz)

Nothing here reads the held-out test rows (data.load_cohort('train') refuses them), changes final_v1, or saves a model.
  1. subgroup_calibration_final_v1.csv  final_v1's saved out-of-fold (OOF) predictions, 5 repetitions, by age band, sex
     and race/ethnicity: n, cases, O/E with an exact Poisson 95% interval, calibration slope and ROC-AUC where the
     case count allows (>= 50 cases for a slope, >= 10 for ROC-AUC; otherwise blank).
  2. age_spline_*.csv  the primary specification with age as a restricted cubic spline (Harrell; 3, 4 or 5 knots at
     the standard percentiles of the fold's training ages) instead of linear, on the SAME 25 outer folds as final_v1.
     Everything else is final_v1's pipeline (model.build) with final_v1's C = 0.1 (chosen in all 25 CV folds).
     Check: the linear candidate must reproduce final_v1's saved OOF predictions.
Choosing a knot count on these folds makes the chosen candidate's CV numbers slightly optimistic; with three
candidates this is small, and it is disclosed. No candidate is evaluated on the held-out test set.
"""

import argparse
import json
from functools import lru_cache
from time import perf_counter

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy.stats import chi2
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.impute import SimpleImputer
from sklearn.metrics import log_loss, roc_auc_score
from sklearn.pipeline import Pipeline
from threadpoolctl import threadpool_limits

from lung_cancer_pipeline import config as C
from lung_cancer_pipeline import data, metrics
from lung_cancer_pipeline.model import build

OUT = C.ROOT / "results" / "experimental_v2"
BANDS, LABELS = [17, 49, 64, 74, 85], ["18-49", "50-64", "65-74", "75-85"]
PCTL = {3: [10, 50, 90], 4: [5, 35, 65, 95], 5: [5, 27.5, 50, 72.5, 95]}  # Harrell, Regression Modeling Strategies
FINAL_C = 0.1


class RCS(BaseEstimator, TransformerMixin):
    """Restricted (natural) cubic spline basis of one column: linear beyond the outer knots; k knots -> k-1 columns.
    Knots = percentiles of the rows passed to fit() (inside each training fold)."""

    def __init__(self, knots=4):
        self.knots = knots

    def fit(self, X, y=None):
        self.knots_ = np.percentile(np.asarray(X, float)[:, 0], PCTL[self.knots])
        assert np.all(np.diff(self.knots_) > 0), f"tied knots {self.knots_}"
        return self

    def transform(self, X):
        x, t = np.asarray(X, float)[:, 0], self.knots_
        k, scale = len(t), (t[-1] - t[0]) ** 2

        def p3(v):
            return np.maximum(v, 0) ** 3

        cols = [x] + [
            (p3(x - t[j]) - p3(x - t[k - 2]) * (t[k - 1] - t[j]) / (t[k - 1] - t[k - 2])
             + p3(x - t[k - 1]) * (t[k - 2] - t[j]) / (t[k - 1] - t[k - 2])) / scale
            for j in range(k - 2)
        ]  # fmt: skip
        return np.column_stack(cols)

    def get_feature_names_out(self, input_features=None):
        return np.array(["age"] + [f"age_rcs{j + 1}" for j in range(self.knots - 2)], dtype=object)


def candidate(knots):
    pipe = build("logreg", "reduced", FINAL_C)
    if knots:
        pipe.set_params(prep__age=Pipeline([("impute", SimpleImputer(strategy="median")), ("rcs", RCS(knots))]))
    return pipe


@lru_cache(maxsize=1)
def _train():  # loaded once per worker process (as in cv.py), not pickled into every task
    return data.load_cohort("train")


def fold_task(name, knots, rep, k, tr, va):
    d = _train()
    y = d["lung_cancer"].to_numpy()
    with threadpool_limits(1):
        return name, rep, k, va, candidate(knots).fit(d.iloc[tr], y[tr]).predict_proba(d.iloc[va])[:, 1]


def oe_row(y, p):
    """observed, expected, O/E and its exact Poisson 95% interval (observed count Poisson, expected fixed)."""
    k, e = int(y.sum()), float(p.sum())
    lo = chi2.ppf(0.025, 2 * k) / 2 if k else 0.0
    return {"cases": k, "expected": e, "oe": k / e, "oe_lo": lo / e, "oe_hi": chi2.ppf(0.975, 2 * k + 2) / 2 / e}


def groups(d):
    band = pd.cut(d["age"], BANDS, labels=LABELS).astype(object).fillna("unknown age")
    return {"age band": band, "sex": d["sex"], "race/ethnicity": d["race_ethnicity"]}


def subgroup_table(d, oof_cols):
    """One row per subgroup; O/E, slope and ROC-AUC averaged over the 5 repetitions (min-max of O/E shown)."""
    y, rows = d["lung_cancer"].to_numpy(), []
    for var, g in groups(d).items():
        for level in sorted(g.unique()):
            m = (g == level).to_numpy()
            ym, cases = y[m], int(y[m].sum())
            per_rep = [oe_row(ym, d.loc[m, c].to_numpy()) for c in oof_cols]
            ps = [d.loc[m, c].to_numpy() for c in oof_cols]
            rows.append({
                "variable": var, "level": level, "n": int(m.sum()), "cases": cases, "prevalence": ym.mean(),
                "mean_predicted": float(np.mean([p.mean() for p in ps])),
                "expected_mean": float(np.mean([r["expected"] for r in per_rep])),
                "oe_mean": float(np.mean([r["oe"] for r in per_rep])),
                "oe_lo": float(np.mean([r["oe_lo"] for r in per_rep])), "oe_hi": float(np.mean([r["oe_hi"] for r in per_rep])),
                "oe_min_over_reps": min(r["oe"] for r in per_rep), "oe_max_over_reps": max(r["oe"] for r in per_rep),
                "cal_slope_mean": float(np.mean([metrics.calibration(ym, p)["cal_slope"] for p in ps])) if cases >= 50 else np.nan,
                "roc_auc_mean": float(np.mean([roc_auc_score(ym, p) for p in ps])) if cases >= 10 and cases < m.sum() else np.nan,
                "reliability": "low (< 20 cases)" if cases < 20 else ("moderate (20-49 cases)" if cases < 50 else "adequate"),
            })  # fmt: skip
    return pd.DataFrame(rows)


def main(workers):
    t0 = perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    d = data.load_cohort("train")  # refuses test rows
    y, g = d["lung_cancer"].to_numpy(), d["participant"].to_numpy()
    saved = pd.read_csv(C.RESULTS / "cv" / "oof_all.csv.gz")
    assert (saved["person_id"].to_numpy() == d["person_id"].to_numpy()).all(), "OOF file and cohort out of order"
    reps = [f"logreg_reduced_rep{r}" for r in range(C.CV["repeats"])]
    d[reps] = saved[reps].to_numpy()

    # 1. final_v1 subgroups (saved predictions only)
    subgroup_table(d, reps).to_csv(OUT / "subgroup_calibration_final_v1.csv", index=False)

    # 2. age spline candidates on final_v1's outer folds
    folds = {r: data.grouped_folds(y, g, C.CV["outer_splits"], C.SEED + r) for r in range(C.CV["repeats"])}
    cands = {"linear (final_v1 spec)": None, "rcs3": 3, "rcs4": 4, "rcs5": 5}
    res = Parallel(n_jobs=workers)(
        delayed(fold_task)(name, kn, r, k, tr, va)
        for name, kn in cands.items()
        for r, fl in folds.items()
        for k, (tr, va) in enumerate(fl)
    )
    oof = {(name, r): np.full(len(y), np.nan) for name in cands for r in folds}
    rows = []
    for name, r, k, va, p in res:
        oof[name, r][va] = p
        yv = y[va]
        cal = metrics.calibration(yv, p)
        rows.append({"candidate": name, "rep": r, "fold": k, "n": len(va), "cases": int(yv.sum()),
                     **metrics.ranking(yv, p), "log_loss": log_loss(yv, p, labels=[0, 1]), "brier": cal["brier"],
                     "cal_intercept": cal["cal_intercept"], "cal_slope": cal["cal_slope"], "oe": cal["oe_ratio"]})  # fmt: skip
    fm = pd.DataFrame(rows)
    fm.to_csv(OUT / "age_spline_folds.csv", index=False)
    harness_diff = max(
        np.abs(oof["linear (final_v1 spec)", r] - d[f"logreg_reduced_rep{r}"].to_numpy()).max() for r in folds
    )
    assert harness_diff < 1e-6, f"linear candidate does not reproduce final_v1's OOF predictions ({harness_diff})"

    cols = ["ap", "roc_auc", "log_loss", "brier", "cal_intercept", "cal_slope", "oe"]
    summ = fm.groupby("candidate", sort=False)[cols].agg(["mean", "std"])
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    base = fm[fm["candidate"] == "linear (final_v1 spec)"].set_index(["rep", "fold"])
    for name in cands:
        dif = fm[fm["candidate"] == name].set_index(["rep", "fold"])
        summ.loc[name, "log_loss_diff_vs_linear_mean"] = (dif["log_loss"] - base["log_loss"]).mean()
        summ.loc[name, "folds_log_loss_better_than_linear"] = int((dif["log_loss"] < base["log_loss"]).sum())
        summ.loc[name, "age_columns"] = 1 if cands[name] is None else cands[name] - 1
    summ.reset_index().to_csv(OUT / "age_spline_summary.csv", index=False)

    band = groups(d)["age band"]
    rows = []
    for name in cands:
        for level in [*LABELS, "unknown age"]:
            m = (band == level).to_numpy()
            per_rep = [oe_row(y[m], oof[name, r][m]) for r in folds]
            rows.append({"candidate": name, "age_band": level, "n": int(m.sum()), "cases": int(y[m].sum()),
                         **{k: float(np.mean([pr[k] for pr in per_rep])) for k in ("expected", "oe", "oe_lo", "oe_hi")},
                         "oe_min_over_reps": min(pr["oe"] for pr in per_rep),
                         "oe_max_over_reps": max(pr["oe"] for pr in per_rep)})  # fmt: skip
    pd.DataFrame(rows).to_csv(OUT / "age_spline_age_bands.csv", index=False)

    run = {"created": pd.Timestamp.now("UTC").isoformat(timespec="seconds"), "training_rows": len(y),
           "training_cases": int(y.sum()), "test_rows_used": 0, "C": FINAL_C, "knot_percentiles": PCTL,
           "folds": f"{C.CV['outer_splits']} x {C.CV['repeats']} (seeds {C.SEED}..{C.SEED + C.CV['repeats'] - 1}), "
                    "identical to final_v1",
           "harness_check_max_abs_diff_vs_final_v1_oof": harness_diff, "wall_s": round(perf_counter() - t0, 1),
           "status": "exploratory; internal (training) validation only; not evaluated on the held-out test set; "
                     "no artifact saved"}  # fmt: skip
    (OUT / "run.json").write_text(json.dumps(run, indent=2))
    print(summ.round(5).to_string())
    print(f"harness check: max |linear - final_v1 OOF| = {harness_diff:.2e}; {run['wall_s']} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    import experimental_v2  # run via the importable module so worker processes can unpickle its functions (Windows)

    experimental_v2.main(ap.parse_args().workers)
