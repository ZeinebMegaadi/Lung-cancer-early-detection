"""Research-quality follow-up, TRAINING ROWS ONLY (2026-12-15) -> results/experimental_v4/.

    python scripts/experimental_v4.py [--workers N]      (about 1-2 min; needs data/processed/cohort.csv.gz and
                                                          results/final_v1/cv/oof_all.csv.gz)

Exploratory and post hoc. Nothing here reads the held-out test rows (data.load_cohort('train') refuses them), changes
final_v1, its threshold or its artifacts, or saves a model. Every number is internal cross-validation on final_v1's
25 outer folds (5 x 5, seeds 42-46) or a re-analysis of final_v1's saved training out-of-fold (OOF) predictions.

  A. Age-band calibration in depth (saved OOF, no fitting): O/E with exact Poisson interval per band and repetition;
     sensitivity to the band boundaries; within-band slope and ROC-AUC; O/E by band for the other saved CV models
     (age only, age + smoking, full set, XGBoost); age band x ever-smoking cells; calibration curves by band.
  B. One pre-stated calibration experiment (fitting): final_v1's reduced pipeline plus one-hot age-band indicators,
     either the 4 report bands or 7 ten-year bands. Question: does letting the model fit a separate level per age
     band remove the band miscalibration WITHOUT worsening out-of-fold log-loss? Each candidate is judged on BOTH
     band schemes, because O/E on the bands a model was given is close to 1 by construction (circular).
  C. Income-group decisions at the frozen threshold (saved OOF): counts, TP/FN, recall/precision/specificity with
     Wilson intervals, recall difference (Newcombe), all repetitions and all 25 folds, threshold sensitivity, and
     recall within smoking and age strata; race/ethnicity with the < 20-case limit stated.
  D. Permutation importance per fold (fitting, all 25 folds): rank stability of each input field.
"""

import argparse
import json
import sys
from functools import lru_cache
from pathlib import Path
from time import perf_counter

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from joblib import Parallel, delayed  # noqa: E402
from sklearn.compose import ColumnTransformer  # noqa: E402
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score  # noqa: E402
from sklearn.pipeline import Pipeline  # noqa: E402
from sklearn.preprocessing import OneHotEncoder  # noqa: E402
from threadpoolctl import threadpool_limits  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from experimental_v2 import BANDS, FINAL_C, LABELS, oe_row  # noqa: E402
from experimental_v3 import nb_interval  # noqa: E402
from rare_event_study import paired_corrected, wilson  # noqa: E402

from lung_cancer_pipeline import config as C  # noqa: E402
from lung_cancer_pipeline import data, metrics  # noqa: E402
from lung_cancer_pipeline.model import build  # noqa: E402

OUT = C.ROOT / "results" / "experimental_v4"
REPS = range(C.CV["repeats"])
# Band schemes for the boundary sensitivity (cut points, right-closed; ages are 18-85, 85 = top code)
SCHEMES = {
    "report (18-49/50-64/65-74/75-85)": [17, 49, 64, 74, 85],
    "ten-year": [17, 29, 39, 49, 59, 69, 79, 85],
    "screening-oriented (18-44/45-54/55-64/65-74/75-85)": [17, 44, 54, 64, 74, 85],
    "shifted -5 (18-44/45-59/60-69/70-85)": [17, 44, 59, 69, 85],
    "shifted +5 (18-54/55-69/70-79/80-85)": [17, 54, 69, 79, 85],
}
OTHER_MODELS = ["logreg_age_only", "logreg_age_smoking", "logreg_reduced", "logreg_full", "xgb_reduced", "xgb_full"]
CANDS = ["linear", "band4", "decade"]
INCOME = ["Below poverty", "Low", "Middle", "High"]


def band_of(age, cuts):
    lab = [f"{a + 1}-{b}" for a, b in zip(cuts[:-1], cuts[1:], strict=True)]
    return pd.cut(age, cuts, labels=lab).astype(object).fillna("unknown age"), lab


def reliability(cases):
    return (
        "insufficient (< 20 cases): no inference" if cases < 20 else ("low (20-49 cases)" if cases < 50 else "adequate")
    )


# ---------------------------------------------------------------- A. age-band calibration (saved OOF, no fitting)
def part_a(d, oof):
    y = d["lung_cancer"].to_numpy()
    band, _ = band_of(d["age"], BANDS)
    rows = []  # per repetition, report bands
    for r in REPS:
        p = oof[f"logreg_reduced_rep{r}"].to_numpy()
        for level in [*LABELS, "unknown age"]:
            m = (band == level).to_numpy()
            if not m.any():
                continue
            o = oe_row(y[m], p[m])
            cal = (
                metrics.calibration(y[m], p[m]) if o["cases"] >= 50 else {"cal_slope": np.nan, "cal_intercept": np.nan}
            )
            rows.append({"rep": r, "age_band": level, "n": int(m.sum()), **o, "observed_minus_expected": o["cases"] - o["expected"],
                         "cal_slope": cal["cal_slope"], "cal_intercept": cal["cal_intercept"],
                         "roc_auc": roc_auc_score(y[m], p[m]) if 0 < o["cases"] < m.sum() else np.nan})  # fmt: skip
    per_rep = pd.DataFrame(rows)

    rows = []  # boundary sensitivity, mean over repetitions
    for scheme, cuts in SCHEMES.items():
        b, lab = band_of(d["age"], cuts)
        for level in lab:
            m = (b == level).to_numpy()
            per = [oe_row(y[m], oof[f"logreg_reduced_rep{r}"].to_numpy()[m]) for r in REPS]
            rows.append({"scheme": scheme, "age_band": level, "n": int(m.sum()), "cases": int(y[m].sum()),
                         **{k: float(np.mean([q[k] for q in per])) for k in ("expected", "oe", "oe_lo", "oe_hi")},
                         "oe_min_over_reps": min(q["oe"] for q in per), "oe_max_over_reps": max(q["oe"] for q in per),
                         "interval_excludes_1": bool(np.mean([q["oe_hi"] for q in per]) < 1 or np.mean([q["oe_lo"] for q in per]) > 1)})  # fmt: skip
    schemes = pd.DataFrame(rows)

    rows = []  # same bands, other saved CV models (does a flexible-in-age model show the same pattern?)
    for model in OTHER_MODELS:
        for level in LABELS:
            m = (band == level).to_numpy()
            per = [oe_row(y[m], oof[f"{model}_rep{r}"].to_numpy()[m]) for r in REPS]
            rows.append({"model": model, "age_band": level, "cases": int(y[m].sum()),
                         **{k: float(np.mean([q[k] for q in per])) for k in ("expected", "oe", "oe_lo", "oe_hi")}})  # fmt: skip
    models = pd.DataFrame(rows)

    ever = np.where(d["smoking_status"].isin(["Current", "Former"]), "ever smoked",
                    np.where(d["smoking_status"] == "Never", "never smoked", "smoking unknown"))  # fmt: skip
    rows = []
    for level in LABELS:
        for s in ["ever smoked", "never smoked"]:
            m = ((band == level).to_numpy()) & (ever == s)
            per = [oe_row(y[m], oof[f"logreg_reduced_rep{r}"].to_numpy()[m]) for r in REPS]
            rows.append({"age_band": level, "smoking": s, "n": int(m.sum()), "cases": int(y[m].sum()),
                         **{k: float(np.mean([q[k] for q in per])) for k in ("expected", "oe", "oe_lo", "oe_hi")},
                         "reliability": reliability(int(y[m].sum()))})  # fmt: skip
    cells = pd.DataFrame(rows)
    return per_rep, schemes, models, cells


def figure_bands(d, oof, path):
    """Observed vs mean predicted risk in quantile bins of predicted risk, within each report age band; repetition 0.
    Wilson 95% intervals on the observed proportion. Log axes; dashed line = perfect calibration."""
    y, p = d["lung_cancer"].to_numpy(), oof["logreg_reduced_rep0"].to_numpy()
    band, _ = band_of(d["age"], BANDS)
    fig, axes = plt.subplots(1, 4, figsize=(11, 3.3), sharex=True, sharey=True)
    for ax, level in zip(axes, LABELS, strict=True):
        m = (band == level).to_numpy()
        ym, pm = y[m], p[m]
        nb = 3 if ym.sum() < 50 else 5
        q = pd.qcut(pm, nb, labels=False, duplicates="drop")
        xs, obs, lo, hi = [], [], [], []
        for b in range(int(q.max()) + 1):
            k = q == b
            xs.append(pm[k].mean())
            obs.append(ym[k].mean())
            a, z = wilson(int(ym[k].sum()), int(k.sum()))
            lo.append(a)
            hi.append(z)
        obs, lo, hi = np.array(obs), np.array(lo), np.array(hi)
        ax.plot([1e-4, 0.1], [1e-4, 0.1], ls="--", lw=1, color="#888888")
        ax.errorbar(xs, np.maximum(obs, 5e-5), yerr=[np.maximum(obs, 5e-5) - np.maximum(lo, 5e-5), hi - np.maximum(obs, 5e-5)],
                    fmt="o-", ms=5, lw=1.6, color="#2a6fb0", capsize=2)  # fmt: skip
        o = oe_row(ym, pm)
        ax.set_title(f"{level}: {o['cases']} cases, O/E {o['oe']:.2f}", fontsize=9.5)
        ax.set_xscale("log")
        ax.set_yscale("log")
        ax.set_xlim(1e-4, 0.1)
        ax.set_ylim(5e-5, 0.1)
        ax.grid(alpha=0.25, lw=0.5)
        ax.set_xlabel("mean predicted risk")
    axes[0].set_ylabel("observed proportion")
    fig.tight_layout()
    fig.savefig(path, dpi=160)
    plt.close(fig)


# ---------------------------------------------------------------- B. age-band indicator candidates (fitting)
def candidate(name):
    base = build("logreg", "reduced", FINAL_C)
    if name == "linear":
        return base
    col = {"band4": "band_report", "decade": "band_decade"}[name]
    extra = [(col, OneHotEncoder(handle_unknown="ignore", sparse_output=False), [col])]
    prep = ColumnTransformer([*base.named_steps["prep"].transformers, *extra], verbose_feature_names_out=False)
    return Pipeline([base.steps[0], ("prep", prep), *base.steps[2:]])


@lru_cache(maxsize=1)
def _train():  # once per worker process
    d = data.load_cohort("train")  # refuses test rows
    return d.assign(band_report=band_of(d["age"], SCHEMES["report (18-49/50-64/65-74/75-85)"])[0],
                    band_decade=band_of(d["age"], SCHEMES["ten-year"])[0])  # fmt: skip


def fold_task(name, rep, k, tr, va):
    d = _train()
    y = d["lung_cancer"].to_numpy()
    with threadpool_limits(1):
        return name, rep, k, va, candidate(name).fit(d.iloc[tr], y[tr]).predict_proba(d.iloc[va])[:, 1]


def perm_task(rep, k, tr, va, n_repeats=5):
    """Permutation importance per INPUT FIELD (its one-hot columns move together) in one validation fold."""
    d = _train()
    y = d["lung_cancer"].to_numpy()
    rng = np.random.default_rng(C.SEED + 100 * rep + k)
    rows = []
    with threadpool_limits(1):
        pipe = candidate("linear").fit(d.iloc[tr], y[tr])
        X = d.iloc[va]
        p0 = pipe.predict_proba(X)[:, 1]
        ap0, ll0 = average_precision_score(y[va], p0), log_loss(y[va], p0, labels=[0, 1])
        for f in C.input_fields("reduced"):
            drops, rises = [], []
            for _ in range(n_repeats):
                Xp = X.copy()
                Xp[f] = rng.permutation(Xp[f].to_numpy())
                pp = pipe.predict_proba(Xp)[:, 1]
                drops.append(ap0 - average_precision_score(y[va], pp))
                rises.append(log_loss(y[va], pp, labels=[0, 1]) - ll0)
            rows.append(
                {"rep": rep, "fold": k, "field": f, "ap_drop": np.mean(drops), "logloss_increase": np.mean(rises)}
            )
    return rows


def part_b(d, folds, oof_saved, workers):
    y = d["lung_cancer"].to_numpy()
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
    h = max(np.abs(oof["linear", r] - oof_saved[f"logreg_reduced_rep{r}"].to_numpy()).max() for r in folds)
    assert h < 1e-6, f"linear candidate does not reproduce final_v1 OOF ({h})"

    summ = fm.groupby("strategy", sort=False)[["ap", "roc_auc", "log_loss", "cal_slope", "oe_ratio"]].agg(
        ["mean", "std"]
    )
    summ.columns = [f"{a}_{b}" for a, b in summ.columns]
    summ = summ.join(
        paired_corrected(fm.replace({"strategy": {"linear": "lr_unweighted"}})).set_index("strategy"), how="left"
    )

    brows = []
    for n in CANDS:
        for scheme in ["report (18-49/50-64/65-74/75-85)", "ten-year"]:
            b, lab = band_of(d["age"], SCHEMES[scheme])
            for level in lab:
                m = (b == level).to_numpy()
                per = [oe_row(y[m], oof[n, r][m]) for r in folds]
                brows.append({"strategy": n, "scheme": scheme, "age_band": level, "cases": int(y[m].sum()),
                              **{k: float(np.mean([q[k] for q in per])) for k in ("expected", "oe", "oe_lo", "oe_hi")}})  # fmt: skip
    return fm, summ.reset_index(), pd.DataFrame(brows), h


def part_d(folds, workers):
    res = Parallel(n_jobs=workers)(
        delayed(perm_task)(r, k, tr, va) for r, fl in folds.items() for k, (tr, va) in enumerate(fl)
    )
    pf = pd.DataFrame([row for rows in res for row in rows])
    pf["rank"] = pf.groupby(["rep", "fold"])["ap_drop"].rank(ascending=False, method="first")
    g = pf.groupby("field")
    summ = pd.DataFrame({
        "ap_drop_mean": g["ap_drop"].mean(), "ap_drop_sd_over_folds": g["ap_drop"].std(),
        "ap_drop_nb_lo": g["ap_drop"].apply(lambda s: nb_interval(s)[1]), "ap_drop_nb_hi": g["ap_drop"].apply(lambda s: nb_interval(s)[2]),
        "folds_positive": g["ap_drop"].apply(lambda s: int((s > 0).sum())), "folds": g.size(),
        "rank_median": g["rank"].median(), "rank_min": g["rank"].min(), "rank_max": g["rank"].max(),
        "folds_top2": g["rank"].apply(lambda s: int((s <= 2).sum())),
        "logloss_increase_mean": g["logloss_increase"].mean(),
        "logloss_nb_lo": g["logloss_increase"].apply(lambda s: nb_interval(s)[1]),
        "logloss_folds_positive": g["logloss_increase"].apply(lambda s: int((s > 0).sum())),
    }).sort_values("ap_drop_mean", ascending=False)  # fmt: skip
    return pf, summ.reset_index()


# ---------------------------------------------------------------- C. income and race/ethnicity (saved OOF)
def newcombe(k1, n1, k2, n2):
    """difference p1 - p2 of independent proportions and its Newcombe (Wilson score, method 10) 95% interval."""
    p1, p2 = k1 / n1, k2 / n2
    l1, u1 = wilson(k1, n1)
    l2, u2 = wilson(k2, n2)
    dlt = p1 - p2
    return dlt, dlt - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), dlt + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)


def decisions(y, flag, p):
    tp, fp = int((flag & (y == 1)).sum()), int((flag & (y == 0)).sum())
    fn, tn = int((~flag & (y == 1)).sum()), int((~flag & (y == 0)).sum())
    rl, rh = wilson(tp, tp + fn)
    pl, ph = wilson(tp, tp + fp) if tp + fp else (np.nan, np.nan)
    sl, sh = wilson(tn, tn + fp)
    o = oe_row(y, p)
    return {"n": len(y), "cases": tp + fn, "tp": tp, "fn": fn, "fp": fp, "tn": tn, "flagged_pct": 100 * flag.mean(),
            "recall": tp / (tp + fn) if tp + fn else np.nan, "recall_lo": rl, "recall_hi": rh,
            "precision": tp / (tp + fp) if tp + fp else np.nan, "precision_lo": pl, "precision_hi": ph,
            "specificity": tn / (tn + fp), "specificity_lo": sl, "specificity_hi": sh,
            "expected": o["expected"], "oe": o["oe"], "oe_lo": o["oe_lo"], "oe_hi": o["oe_hi"],
            "roc_auc": roc_auc_score(y, p) if 0 < y.sum() < len(y) else np.nan}  # fmt: skip


def part_c(d, oof, folds, thr):
    y = d["lung_cancer"].to_numpy()
    inc = d["income_group"].to_numpy()
    ever = d["smoking_status"].isin(["Current", "Former"]).to_numpy()
    p0 = oof["logreg_reduced_rep0"].to_numpy()
    f0 = p0 >= thr
    rows = []
    for var, col in (("income_group", d["income_group"]), ("race_ethnicity", d["race_ethnicity"])):
        for level in col.value_counts().index:
            m = (col == level).to_numpy()
            rec = [
                ((oof[f"logreg_reduced_rep{r}"].to_numpy()[m] >= thr) & (y[m] == 1)).sum() / y[m].sum() for r in REPS
            ]
            c = decisions(y[m], f0[m], p0[m])
            rows.append({"variable": var, "level": level, **c, "recall_min_over_reps": min(rec),
                         "recall_max_over_reps": max(rec), "reliability": reliability(c["cases"])})  # fmt: skip
    table = pd.DataFrame(rows)

    # recall difference: each income group vs all other income groups, repetition 0
    diffs = []
    for level in INCOME:
        a = (inc == level) & (y == 1)
        b = (inc != level) & (y == 1)
        dlt, lo, hi = newcombe(int(f0[a].sum()), int(a.sum()), int(f0[b].sum()), int(b.sum()))
        diffs.append({"income_group": level, "recall": f0[a].mean(), "recall_others": f0[b].mean(),
                      "difference": dlt, "diff_lo": lo, "diff_hi": hi})  # fmt: skip
    diffs = pd.DataFrame(diffs)

    # fold level: recall per income group in each of the 25 validation folds
    frows = []
    for r, fl in folds.items():
        p = oof[f"logreg_reduced_rep{r}"].to_numpy()
        for k, (_, va) in enumerate(fl):
            for level in INCOME:
                m = np.zeros(len(y), bool)
                m[va] = True
                m &= (inc == level) & (y == 1)
                frows.append(
                    {"rep": r, "fold": k, "income_group": level, "cases": int(m.sum()), "tp": int((p[m] >= thr).sum())}
                )
    ff = pd.DataFrame(frows)
    ff["recall"] = ff["tp"] / ff["cases"]
    wide = ff.pivot_table(index=["rep", "fold"], columns="income_group", values="recall")
    others = ff[ff["income_group"] != "High"].groupby(["rep", "fold"])[["tp", "cases"]].sum()
    gap = wide["High"] - others["tp"] / others["cases"]
    fold_summary = ff.groupby("income_group").agg(cases_per_fold_mean=("cases", "mean"), recall_median=("recall", "median"),
                                                  recall_q1=("recall", lambda s: s.quantile(0.25)),
                                                  recall_q3=("recall", lambda s: s.quantile(0.75)),
                                                  recall_min=("recall", "min"), recall_max=("recall", "max")).reindex(INCOME)  # fmt: skip
    fold_summary["folds_high_below_others"] = np.nan
    fold_summary.loc["High", "folds_high_below_others"] = int((gap < 0).sum())
    fold_summary.loc["High", "gap_vs_others_mean"] = gap.mean()

    # threshold sensitivity (mean over repetitions); descriptive only, final_v1's threshold is not changed
    grid = [0.005, 0.0075, thr, 0.0125, 0.015, 0.02]
    trows = []
    for t in grid:
        for level in INCOME:
            m = (inc == level) & (y == 1)
            rec = [(oof[f"logreg_reduced_rep{r}"].to_numpy()[m] >= t).mean() for r in REPS]
            fl = [(oof[f"logreg_reduced_rep{r}"].to_numpy()[inc == level] >= t).mean() * 100 for r in REPS]
            trows.append({"threshold": t, "frozen": bool(t == thr), "income_group": level, "recall": np.mean(rec),
                          "flagged_pct": np.mean(fl)})  # fmt: skip
    thresholds = pd.DataFrame(trows)

    # strata: recall within ever/never smoking and age < 65 / >= 65, by income group (repetition 0)
    srows = []
    for sname, smask in (("ever smoked", ever), ("never smoked", d["smoking_status"].eq("Never").to_numpy()),
                         ("age < 65", (d["age"] < 65).to_numpy()), ("age >= 65", (d["age"] >= 65).to_numpy())):  # fmt: skip
        for level in INCOME:
            m = smask & (inc == level) & (y == 1)
            k, n = int(f0[m].sum()), int(m.sum())
            lo, hi = wilson(k, n)
            srows.append({"stratum": sname, "income_group": level, "cases": n, "tp": k, "recall": k / n if n else np.nan,
                          "recall_lo": lo, "recall_hi": hi, "median_p_cases": float(np.median(p0[m])) if n else np.nan,
                          "reliability": reliability(n)})  # fmt: skip
    strata = pd.DataFrame(srows)

    prow = []  # who the cases are, by income group
    for level in INCOME:
        m = (inc == level) & (y == 1)
        c = d[m]
        prow.append({"income_group": level, "cases": int(m.sum()), "median_age": float(c["age"].median()),
                     "age65plus": float((c["age"] >= 65).mean()), "ever_smoked": float(ever[m].mean()),
                     "current_smoker": float((c["smoking_status"] == "Current").mean()),
                     "median_p_cases": float(np.median(p0[m])), "median_p_noncases": float(np.median(p0[(inc == level) & (y == 0)]))})  # fmt: skip
    profile = pd.DataFrame(prow)
    return table, diffs, fold_summary.reset_index(), thresholds, strata, profile


def main(workers):
    t0 = perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    d = _train()
    oof = pd.read_csv(C.RESULTS / "cv" / "oof_all.csv.gz")
    assert (oof["person_id"].to_numpy() == d["person_id"].to_numpy()).all(), "OOF file and cohort out of order"
    thr = json.loads((C.ROOT / "models" / "final_v1" / "lr_reduced.json").read_text())["thresholds"]["recall_0.60"]
    y, g = d["lung_cancer"].to_numpy(), d["participant"].to_numpy()
    folds = {r: data.grouped_folds(y, g, C.CV["outer_splits"], C.SEED + r) for r in REPS}
    for r, fl in folds.items():  # the saved fold assignment must be the one regenerated here
        assert all((oof[f"fold_rep{r}"].to_numpy()[va] == k).all() for k, (_, va) in enumerate(fl)), (
            f"fold mismatch rep {r}"
        )

    per_rep, schemes, models, cells = part_a(d, oof)
    per_rep.to_csv(OUT / "age_band_by_repetition.csv", index=False)
    schemes.to_csv(OUT / "age_band_boundary_sensitivity.csv", index=False)
    models.to_csv(OUT / "age_band_other_models.csv", index=False)
    cells.to_csv(OUT / "age_band_by_smoking.csv", index=False)
    (OUT / "figures").mkdir(exist_ok=True)
    figure_bands(d, oof, OUT / "figures" / "calibration_by_age_band.png")

    fm, summ, bands, h = part_b(d, folds, oof, workers)
    fm.to_csv(OUT / "ageband_candidates_folds.csv", index=False)
    summ.to_csv(OUT / "ageband_candidates_summary.csv", index=False)
    bands.to_csv(OUT / "ageband_candidates_bands.csv", index=False)

    for name, df in zip(["subgroup_decisions", "income_recall_difference", "income_fold_recall", "income_threshold_sensitivity",
                         "income_recall_by_stratum", "income_case_profile"], part_c(d, oof, folds, thr), strict=True):  # fmt: skip
        df.to_csv(OUT / f"{name}.csv", index=False)

    pf, ps = part_d(folds, workers)
    pf.to_csv(OUT / "permutation_importance_folds.csv", index=False)
    ps.to_csv(OUT / "permutation_importance_stability.csv", index=False)

    run = {"created": pd.Timestamp.now("UTC").isoformat(timespec="seconds"), "script": "scripts/experimental_v4.py",
           "training_rows": len(d), "training_cases": int(y.sum()), "test_rows_used": 0, "C": FINAL_C,
           "frozen_threshold": thr, "folds": "final_v1 outer folds: 5 x 5 (seeds 42-46); fold assignment checked against oof_all.csv.gz",
           "harness_checks": {"linear_vs_final_v1_oof": h}, "wall_s": round(perf_counter() - t0, 1),
           "status": "exploratory, post hoc; training rows only; no model saved; final_v1 unchanged; nothing adopted"}  # fmt: skip
    (OUT / "run.json").write_text(json.dumps(run, indent=2))
    pd.set_option("display.width", 220)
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
                "log_loss_diff_mean",
                "log_loss_nb_lo",
                "log_loss_nb_hi",
                "log_loss_folds_better",
            ]
        ]
        .round(5)
        .to_string()
    )
    print(f"harness {h:.2e}; {run['wall_s']} s")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    import experimental_v4  # importable module so worker processes can unpickle its functions (Windows)

    experimental_v4.main(ap.parse_args().workers)
