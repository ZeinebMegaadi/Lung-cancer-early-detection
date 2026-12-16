"""Final-report audit follow-up, TRAINING ROWS ONLY (2026-12-15) -> results/experimental_v3/.

    python scripts/experimental_v3.py [--workers N]      (about 1-2 min; needs data/processed/cohort.csv.gz,
                                                          data/clean/nhis_lung_cancer_clean.csv,
                                                          results/final_v1/cv/oof_all.csv.gz)

Exploratory. Nothing here reads the held-out test rows (data.load_cohort('train') refuses them), changes final_v1 or
saves a model. Two questions left open by the report, plus three re-analyses of saved outputs (no fitting):

  A. Specification checks on final_v1's 25 outer folds (C = 0.1, the value final_v1 chose in every fold); each
     candidate is final_v1's reduced pipeline with ONE addition:
       age_x_smoking   age x ever-smoking interaction (untested explanation of the age-band miscalibration)
       year            survey year (one-hot)                    } decomposition of the +0.0012 AP of the regional
       region          Census region (one-hot)                  } ablation in results/rare_event_v1: does the gain
       region_year     both main effects                        } come from region-year identity (20 cells) rather
       region_x_year   one-hot of the 20 region x year cells    } than from the variables' measured values?
       regional3       the 3 regional variables (= rare_event_v1 lr_reduced_regional, harness check)
     year and region are diagnostic only: a model with survey year cannot be applied to a later year.
     Harness checks: the linear candidate reproduces final_v1's saved OOF predictions; regional3 reproduces the
     rare-event study's fold APs.
  B. Nadeau-Bengio corrected 95% intervals for final_v1's paired CV comparisons (results/final_v1/cv/fold_metrics.csv).
  C. Income-group recall at the frozen threshold in all 5 CV repetitions (saved OOF), and the case profile by income.
  D. Descriptive odds ratios on the corrected TRAINING cohort (the midterm EDA used all 149,928 interviews before the
     population correction, test rows included).
"""

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from scipy import stats
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from statsmodels.stats.contingency_tables import StratifiedTable, Table2x2
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from experimental_v2 import BANDS, FINAL_C, LABELS, oe_row  # noqa: E402
from rare_event_study import REGIONAL, paired_corrected, wilson  # noqa: E402

from lung_cancer_pipeline import config as C  # noqa: E402
from lung_cancer_pipeline import data, metrics  # noqa: E402
from lung_cancer_pipeline.model import build  # noqa: E402

OUT = C.ROOT / "results" / "experimental_v3"
YEARS, REGIONS = [2019, 2020, 2021, 2022, 2023], ["Northeast", "Midwest", "South", "West"]
CANDS = ["linear", "age_x_smoking", "year", "region", "region_year", "region_x_year", "regional3"]
CELLS = [f"{r}_{y}" for r in REGIONS for y in YEARS]


class AgeTimesEver(BaseEstimator, TransformerMixin):
    """age (median-imputed with the fit rows' median) x 1[smoking_ever == 'Ever']."""

    def fit(self, X, y=None):
        self.median_ = float(np.nanmedian(pd.to_numeric(X["age"], errors="coerce")))
        return self

    def transform(self, X):
        age = pd.to_numeric(X["age"], errors="coerce").fillna(self.median_).to_numpy(float)
        return (age * (X["smoking_ever"] == "Ever").to_numpy(float))[:, None]

    def get_feature_names_out(self, input_features=None):
        return np.array(["age_x_ever"], dtype=object)


def candidate(name):
    base = build("logreg", "reduced", FINAL_C)
    if name == "linear":
        return base
    extra = {
        "age_x_smoking": [("age_x_ever", AgeTimesEver(), ["age", "smoking_ever"])],
        "year": [("year", OneHotEncoder(categories=[YEARS], sparse_output=False), ["year"])],
        "region": [("region", OneHotEncoder(categories=[REGIONS], sparse_output=False), ["region"])],
        "regional3": [("regional", SimpleImputer(strategy="median"), REGIONAL)],
    }
    extra["region_year"] = extra["region"] + extra["year"]
    extra["region_x_year"] = [("cell", OneHotEncoder(categories=[CELLS], sparse_output=False), ["region_year_cell"])]
    prep = ColumnTransformer([*base.named_steps["prep"].transformers, *extra[name]], verbose_feature_names_out=False)
    return Pipeline([base.steps[0], ("prep", prep), *base.steps[2:]])


@lru_cache(maxsize=1)
def _train():  # once per worker process, as in experimental_v2
    d = data.load_cohort("train")  # refuses test rows
    clean = pd.read_csv(C.CLEAN / "nhis_lung_cancer_clean.csv", usecols=["person_id", "region", *REGIONAL])
    d = d.merge(clean, on="person_id", how="left", validate="one_to_one")
    assert d[["region", *REGIONAL]].notna().all().all(), "regional join incomplete"
    return d.assign(region_year_cell=d["region"] + "_" + d["year"].astype(str))


def fold_task(name, rep, k, tr, va):
    d = _train()
    y = d["lung_cancer"].to_numpy()
    with threadpool_limits(1):
        return name, rep, k, va, candidate(name).fit(d.iloc[tr], y[tr]).predict_proba(d.iloc[va])[:, 1]


def nb_interval(diff, ratio=0.25):
    """mean, Nadeau-Bengio corrected 95% interval of a paired fold difference (J folds, t with J-1 df)."""
    diff = np.asarray(diff, float)
    j = len(diff)
    h = stats.t.ppf(0.975, j - 1) * diff.std(ddof=1) * np.sqrt(1 / j + ratio)
    return diff.mean(), diff.mean() - h, diff.mean() + h


def part_a(d, workers):
    y, g = d["lung_cancer"].to_numpy(), d["participant"].to_numpy()
    folds = {r: data.grouped_folds(y, g, C.CV["outer_splits"], C.SEED + r) for r in range(C.CV["repeats"])}
    res = Parallel(n_jobs=workers)(
        delayed(fold_task)(n, r, k, tr, va) for n in CANDS for r, fl in folds.items() for k, (tr, va) in enumerate(fl)
    )
    oof = {(n, r): np.full(len(y), np.nan) for n in CANDS for r in folds}
    rows = []
    for n, r, k, va, p in res:
        oof[n, r][va] = p
        cal = metrics.calibration(y[va], p)
        rows.append({"strategy": n, "rep": r, "fold": k, "n": len(va), "cases": int(y[va].sum()),
                     **metrics.ranking(y[va], p), "log_loss": log_loss(y[va], p, labels=[0, 1]),
                     "cal_slope": cal["cal_slope"], "oe_ratio": cal["oe_ratio"]})  # fmt: skip
    fm = pd.DataFrame(rows)

    saved = pd.read_csv(C.RESULTS / "cv" / "oof_all.csv.gz")
    assert (saved["person_id"].to_numpy() == d["person_id"].to_numpy()).all(), "OOF file and cohort out of order"
    h1 = max(np.abs(oof["linear", r] - saved[f"logreg_reduced_rep{r}"].to_numpy()).max() for r in folds)
    assert h1 < 1e-6, f"linear candidate does not reproduce final_v1 OOF ({h1})"
    rare = pd.read_csv(C.ROOT / "results" / "rare_event_v1" / "fold_metrics.csv")
    rare = rare[rare["strategy"] == "lr_reduced_regional"].set_index(["rep", "fold"])["ap"]
    h2 = float((fm[fm["strategy"] == "regional3"].set_index(["rep", "fold"])["ap"] - rare).abs().max())
    assert h2 < 1e-9, f"regional3 does not reproduce rare_event_v1 ({h2})"

    summ = fm.groupby("strategy", sort=False)[["ap", "roc_auc", "log_loss", "cal_slope", "oe_ratio"]].agg(
        ["mean", "std"]
    )
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    paired = paired_corrected(fm.replace({"strategy": {"linear": "lr_unweighted"}}))
    summ = summ.join(paired.set_index("strategy"), how="left")

    band = pd.cut(d["age"], BANDS, labels=LABELS).astype(object).fillna("unknown age")
    brows = []
    for n in CANDS:
        for level in LABELS:
            m = (band == level).to_numpy()
            per = [oe_row(y[m], oof[n, r][m]) for r in folds]
            brows.append(
                {
                    "strategy": n,
                    "age_band": level,
                    "n": int(m.sum()),
                    "cases": int(y[m].sum()),
                    **{k: float(np.mean([p[k] for p in per])) for k in ("expected", "oe", "oe_lo", "oe_hi")},
                }
            )
    return fm, summ.reset_index(), pd.DataFrame(brows), {"linear_vs_final_v1_oof": h1, "regional3_vs_rare_event": h2}


def part_b():
    fm = pd.read_csv(C.RESULTS / "cv" / "fold_metrics.csv").set_index(["cohort", "analysis", "rep", "fold"])
    rows = []
    for cohort, a, b in [("all", "logreg_full", "logreg_reduced"), ("all", "xgb_reduced", "logreg_reduced"),
                         ("all", "logreg_reduced", "logreg_age_smoking"), ("all", "logreg_age_smoking", "logreg_age_only"),
                         ("all", "xgb_full", "logreg_full"), ("recent", "logreg_full", "logreg_reduced")]:  # fmt: skip
        for m in ("ap", "roc_auc"):
            diff = fm.loc[(cohort, a), m] - fm.loc[(cohort, b), m]
            mean, lo, hi = nb_interval(diff)
            rows.append(
                {
                    "cohort": cohort,
                    "a": a,
                    "b": b,
                    "metric": m,
                    "diff_mean": mean,
                    "nb_lo": lo,
                    "nb_hi": hi,
                    "folds_a_higher": int((diff > 0).sum()),
                    "folds": len(diff),
                }
            )
    return pd.DataFrame(rows)


def part_c(d):
    saved = pd.read_csv(C.RESULTS / "cv" / "oof_all.csv.gz")
    thr = json.loads((C.ROOT / "models" / "final_v1" / "lr_reduced.json").read_text())["thresholds"]["recall_0.60"]
    cases = d["lung_cancer"].to_numpy() == 1
    rows = []
    for level in ["Below poverty", "Low", "Middle", "High"]:
        m = cases & (d["income_group"] == level).to_numpy()
        rec = [(saved.loc[m, f"logreg_reduced_rep{r}"] >= thr).mean() for r in range(C.CV["repeats"])]
        k0 = int((saved.loc[m, "logreg_reduced_rep0"] >= thr).sum())
        lo, hi = wilson(k0, int(m.sum()))
        c = d[m]
        rows.append({"income_group": level, "cases": int(m.sum()), "recall_rep0": rec[0], "recall_rep0_lo": lo,
                     "recall_rep0_hi": hi, "recall_min_over_reps": min(rec), "recall_max_over_reps": max(rec),
                     "cases_median_age": float(c["age"].median()), "cases_age65plus": float((c["age"] >= 65).mean()),
                     "cases_ever_smoked": float(c["smoking_status"].isin(["Current", "Former"]).mean())})  # fmt: skip
    return pd.DataFrame(rows)


def part_d(d):
    y = d["lung_cancer"].to_numpy()
    band = pd.cut(d["age"], BANDS, labels=LABELS).astype(object)
    ever = d["smoking_status"].isin(["Current", "Former"]).to_numpy()
    known_smk = d["smoking_status"].isin(["Current", "Former", "Never"]).to_numpy()
    rows = []

    def tab2(e, yy):  # rows exposed / unexposed, columns case / non-case
        return pd.crosstab(e, yy).reindex(index=[True, False], columns=[1, 0], fill_value=0).to_numpy()

    def add(name, expo, keep, strata=None, adj=""):
        t = Table2x2(tab2(expo[keep], y[keep]))
        lo, hi = t.oddsratio_confint()
        row = {"factor": name, "n": int(keep.sum()), "cases_exposed": int((expo & keep & (y == 1)).sum()),
               "cases_unexposed": int((~expo & keep & (y == 1)).sum()), "crude_or": t.oddsratio, "crude_lo": lo,
               "crude_hi": hi}  # fmt: skip
        if strata is not None:
            st = StratifiedTable(
                [tab2(expo[keep & (strata == s)], y[keep & (strata == s)]) for s in pd.unique(strata[keep])]
            )
            row |= {
                "adjusted_for": adj,
                "mh_or": st.oddsratio_pooled,
                "mh_lo": st.oddsratio_pooled_confint()[0],
                "mh_hi": st.oddsratio_pooled_confint()[1],
            }
        rows.append(row)

    age_known = band.notna().to_numpy()
    add("ever smoked", ever, known_smk & age_known, band.to_numpy(), "age band")
    for cond in ["copd", "heart_disease", "hypertension", "diabetes", "asthma"]:
        keep = d[cond].isin(["Yes", "No"]).to_numpy() & known_smk
        add(cond, (d[cond] == "Yes").to_numpy(), keep, np.where(ever, "ever", "never"), "ever smoking")
    e = d["ever_ecigarette"]
    add("ever e-cigarette", (e == "Yes").to_numpy(), e.isin(["Yes", "No"]).to_numpy())
    out = pd.DataFrame(rows)
    ages = d.groupby("lung_cancer")["age"].median()
    meta = {
        "rows": len(d),
        "cases": int(y.sum()),
        "median_age_cases": float(ages[1]),
        "median_age_noncases": float(ages[0]),
    }
    return out, meta


def main(workers):
    t0 = perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    d = _train()
    fm, summ, bands, harness = part_a(d, workers)
    fm.to_csv(OUT / "spec_fold_metrics.csv", index=False)
    summ.to_csv(OUT / "spec_summary.csv", index=False)
    bands.to_csv(OUT / "spec_age_bands.csv", index=False)
    part_b().to_csv(OUT / "final_v1_paired_nadeau_bengio.csv", index=False)
    part_c(d).to_csv(OUT / "income_recall_stability.csv", index=False)
    ors, meta = part_d(d)
    ors.to_csv(OUT / "training_cohort_odds_ratios.csv", index=False)
    run = {"created": pd.Timestamp.now("UTC").isoformat(timespec="seconds"), "script": "scripts/experimental_v3.py",
           "training_rows": len(d), "training_cases": int(d["lung_cancer"].sum()), "test_rows_used": 0, "C": FINAL_C,
           "folds": "final_v1 outer folds: 5 x 5 (seeds 42-46)", "harness_checks": harness, "descriptive": meta,
           "wall_s": round(perf_counter() - t0, 1),
           "status": "exploratory; training rows only; no model saved; final_v1 unchanged; nothing adopted"}  # fmt: skip
    (OUT / "run.json").write_text(json.dumps(run, indent=2))
    pd.set_option("display.width", 200)
    print(
        summ[
            [
                "strategy",
                "ap_mean",
                "log_loss_mean",
                "cal_slope_mean",
                "ap_diff_mean",
                "ap_nb_lo",
                "ap_nb_hi",
                "ap_folds_better",
                "log_loss_diff_mean",
                "log_loss_nb_lo",
                "log_loss_nb_hi",
            ]
        ]
        .round(5)
        .to_string()
    )
    print(f"harness: {harness}; {run['wall_s']} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    import experimental_v3  # importable module so worker processes can unpickle its functions (Windows)

    experimental_v3.main(ap.parse_args().workers)
