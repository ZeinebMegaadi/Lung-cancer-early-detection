"""Rare-event strategy study, TRAINING ROWS ONLY -> results/rare_event_v1/.

    python scripts/rare_event_study.py --workers 16        (about 10 min on 20 cores; needs data/processed/cohort.csv.gz)

Question: does any class-imbalance strategy (class weights, resampling, tree ensembles, recalibration) or the regional
features improve on final_v1's unweighted logistic regression, judged on ranking (AP), probability quality
(log-loss, calibration) and decisions at a training-chosen threshold? final_v1 is NOT changed and the held-out test
rows are never loaded (data.load_cohort refuses them).

Design (identical folds to final_v1's CV: 5 participant-grouped stratified folds x 5 repetitions, seeds 42..46):
  - every strategy is the final_v1 reduced-feature pipeline (model.build) with one thing changed;
  - logistic-regression C is fixed at 0.1, the value final_v1 selected on training data (not re-tuned per strategy);
  - resampling happens inside the fitted pipeline (imblearn), i.e. on the outer-training part only, never on
    validation rows; calibration (CalibratedClassifierCV, 3 folds) is fitted on the outer-training part only;
  - decision thresholds (recall >= 0.60, max F1) come from 3 inner grouped folds of the outer-training part;
  - fold scores share training rows, so we report mean, SD, range and SD of repetition means; no significance tests.
SMOTE is NOT run: 10 of the 11 inputs are categorical one-hot columns; interpolating them creates fractional category
memberships that correspond to no possible respondent, and SMOTE-NC on almost-all-categorical data reduces to copying
the neighbours' categories, i.e. close to random oversampling, which is tested directly.
"""

import argparse
import json
import platform
import sys
import warnings
from datetime import UTC, datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import log_loss
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lung_cancer_pipeline import config as C  # noqa: E402
from lung_cancer_pipeline import cv, data, metrics  # noqa: E402
from lung_cancer_pipeline.model import build, uspstf_proxy  # noqa: E402

OUT = C.ROOT / "results" / "rare_event_v1"
LR_C = 0.1  # final_v1's training-selected C (models/final_v1/lr_reduced.json)
REGIONAL = ["pm25_mean", "smoking_rate", "lung_cancer_incidence"]
FROZEN_THRESHOLD_NAME = "recall_0.60"
RATIO = None  # negatives / positives in the training rows, set in main()

STRATEGIES = {  # name: (family, description)
    "majority": ("baseline", "always predicts the training prevalence (DummyClassifier, prior)"),
    "lr_unweighted": ("logistic", "final_v1 configuration: L2 logistic regression, C=0.1, no weighting"),
    "lr_w5": ("logistic", "positive-class weight 5"),
    "lr_w20": ("logistic", "positive-class weight 20"),
    "lr_balanced": ("logistic", "class_weight='balanced' (positive weight ~ 242)"),
    "lr_balanced_sigmoid": ("logistic", "balanced weighting, then Platt (sigmoid) recalibration on training folds"),
    "lr_ros_1to1": ("resampling", "random oversampling of cases to 1:1 inside the training part"),
    "lr_rus_1to10": ("resampling", "random undersampling of non-cases to 10:1 inside the training part"),
    "rf": ("forest", "random forest, 300 trees, min_samples_leaf=50, max_features='sqrt', no weighting"),
    "rf_balanced": ("forest", "same forest, class_weight='balanced_subsample'"),
    "xgb": ("boosting", "XGBoost E1 default (300 trees, depth 4, lr 0.05), unweighted (= final_v1 xgb_reduced)"),
    "xgb_spw_sqrt": ("boosting", "same, scale_pos_weight = sqrt(neg/pos) ~ 15.6"),
    "xgb_spw_full": ("boosting", "same, scale_pos_weight = neg/pos ~ 242"),
    "xgb_sigmoid": ("boosting", "unweighted XGBoost + sigmoid recalibration on training folds"),
    "xgb_isotonic": ("boosting", "unweighted XGBoost + isotonic recalibration on training folds"),
    "lr_reduced_regional": ("ablation", "final_v1 configuration + the 3 regional-context variables"),
}


def make(name):
    """A fresh, unfitted estimator for one strategy. Everything fitted is fitted inside .fit() on the rows passed."""
    if name == "majority":
        return DummyClassifier(strategy="prior")
    if name.startswith("lr_") and name != "lr_reduced_regional":
        pipe = build("logreg", "reduced", LR_C)
        if name == "lr_w5":
            pipe.set_params(model__class_weight={0: 1, 1: 5})
        elif name == "lr_w20":
            pipe.set_params(model__class_weight={0: 1, 1: 20})
        elif name.startswith("lr_balanced"):
            pipe.set_params(model__class_weight="balanced")
        if name == "lr_balanced_sigmoid":
            return CalibratedClassifierCV(pipe, method="sigmoid", cv=3)
        if name in ("lr_ros_1to1", "lr_rus_1to10"):
            from imblearn.over_sampling import RandomOverSampler
            from imblearn.pipeline import Pipeline as ImbPipeline
            from imblearn.under_sampling import RandomUnderSampler

            sampler = (
                RandomOverSampler(sampling_strategy=1.0, random_state=C.SEED)
                if name == "lr_ros_1to1"
                else RandomUnderSampler(sampling_strategy=0.1, random_state=C.SEED)
            )
            return ImbPipeline(pipe.steps[:-1] + [("sample", sampler), pipe.steps[-1]])
        return pipe
    if name.startswith("rf"):
        prep = build("xgb", "reduced").steps[:2]  # derive + one-hot (no scaling needed for trees)
        rf = RandomForestClassifier(
            n_estimators=300,
            min_samples_leaf=50,
            max_features="sqrt",
            class_weight="balanced_subsample" if name == "rf_balanced" else None,
            n_jobs=1,
            random_state=C.SEED,
        )
        return Pipeline(prep + [("model", rf)])
    if name.startswith("xgb"):
        pipe = build("xgb", "reduced")
        if name == "xgb_spw_sqrt":
            pipe.set_params(model__scale_pos_weight=float(np.sqrt(RATIO)))
        elif name == "xgb_spw_full":
            pipe.set_params(model__scale_pos_weight=float(RATIO))
        if name in ("xgb_sigmoid", "xgb_isotonic"):
            return CalibratedClassifierCV(pipe, method=name.split("_")[1], cv=3)
        return pipe
    if name == "lr_reduced_regional":
        base = build("logreg", "reduced", LR_C)
        prep = base.named_steps["prep"]
        prep = ColumnTransformer(
            [*prep.transformers, ("regional", SimpleImputer(strategy="median"), REGIONAL)],
            verbose_feature_names_out=False,
        )
        return Pipeline([base.steps[0], ("prep", prep), ("scale", StandardScaler()), base.steps[-1]])
    raise ValueError(name)


def decision_metrics(y, flag):
    c = metrics.confusion(y, flag)
    tp, fp, fn, tn = (float(c[k]) for k in ("tp", "fp", "fn", "tn"))
    den = np.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    c["mcc"] = (tp * tn - fp * fn) / den if den else 0.0
    c["accuracy"] = (tp + tn) / (tp + fp + fn + tn)
    c["balanced_accuracy"] = np.nanmean([c["recall"], c["specificity"]])
    c["fpr"] = 1 - c["specificity"]
    c["fnr"] = 1 - c["recall"]
    return c


def prob_metrics(y, p):
    out = {**metrics.ranking(y, p), "log_loss": log_loss(y, p, labels=[0, 1])}
    try:
        out |= metrics.calibration(y, p)
    except Exception:  # constant predictions (majority): the calibration slope is not estimable
        out |= {"oe_ratio": y.sum() / p.sum(), "mean_p": p.mean(), "brier": float(np.mean((p - y) ** 2))}
    return out


def outer_task(name, rep, k, tr, va, regional, ratio):
    global RATIO
    RATIO = ratio
    d = cv._train("all")  # cached per worker process (same rows and order as data.load_cohort("train"))
    if name == "lr_reduced_regional":
        d = d.assign(**dict(zip(REGIONAL, regional.T, strict=True)))
    y = d["lung_cancer"].to_numpy()
    inner = data.grouped_folds(y[tr], d["participant"].to_numpy()[tr], C.CV["inner_splits"], C.SEED)
    with threadpool_limits(1), warnings.catch_warnings():
        warnings.simplefilter("ignore")
        t0 = perf_counter()
        p_in = np.full(len(tr), np.nan)
        for a, b in inner:
            p_in[b] = make(name).fit(d.iloc[tr[a]], y[tr[a]]).predict_proba(d.iloc[tr[b]])[:, 1]
        thr = metrics.thresholds(y[tr], p_in)
        p = make(name).fit(d.iloc[tr], y[tr]).predict_proba(d.iloc[va])[:, 1]
        secs = perf_counter() - t0
    row = {"strategy": name, "rep": rep, "fold": k, "n": len(va), "cases": int(y[va].sum()), "fit_s": secs}
    row |= prob_metrics(y[va], p)
    for op in ("fixed_0.5", FROZEN_THRESHOLD_NAME, "max_f1"):
        row[f"thr_{op}"] = thr[op]
        row |= {f"{op}_{m}": v for m, v in decision_metrics(y[va], (p >= thr[op]).astype(int)).items()}
    return row, (name, rep, va, p)


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return c - h, c + h


def threshold_sweep(oof, y, frozen):
    """final_v1 primary model, training out-of-fold predictions (all 5 repetitions): decisions over a threshold grid."""
    grid = sorted({0.001, 0.002, 0.003, 0.004, 0.005, 0.0075, 0.0125, 0.015, 0.03, 0.05, 0.1, 0.5, *frozen.values()})
    rows = []
    for t in grid:
        per_rep = [decision_metrics(y, (oof[f"logreg_reduced_rep{r}"].to_numpy() >= t).astype(int)) for r in range(5)]
        df = pd.DataFrame(per_rep)
        rows.append(
            {
                "threshold": t,
                "frozen_operating_point": next((k for k, v in frozen.items() if v == t), ""),
                **{k: df[k].mean() for k in df.columns},
                "recall_min_over_reps": df["recall"].min(),
                "recall_max_over_reps": df["recall"].max(),
            }
        )
    return pd.DataFrame(rows)


def subgroups(d, oof, threshold):
    """Operating metrics of final_v1's primary model by group at its frozen threshold; training OOF, repetition 0."""
    p = oof["logreg_reduced_rep0"].to_numpy()
    y = d["lung_cancer"].to_numpy()
    flag = (p >= threshold).astype(int)
    age = (
        pd.cut(d["age"], [17, 49, 64, 74, 85], labels=["18-49", "50-64", "65-74", "75-85"])
        .astype(object)
        .fillna("age unknown")
    )
    rows = []
    for var, col in (
        ("sex", d["sex"]),
        ("race_ethnicity", d["race_ethnicity"]),
        ("income_group", d["income_group"]),
        ("age_band", age),
    ):
        for level in sorted(col.unique()):
            m = (col == level).to_numpy()
            c = decision_metrics(y[m], flag[m])
            cases = int(y[m].sum())
            rlo, rhi = wilson(c["tp"], cases)
            plo, phi = wilson(c["tp"], int(c["n_flagged"]))
            rows.append(
                {
                    "variable": var,
                    "level": level,
                    "n": int(m.sum()),
                    "cases": cases,
                    "flagged_pct": c["flagged_pct"],
                    "recall": c["recall"],
                    "recall_lo": rlo,
                    "recall_hi": rhi,
                    "precision": c["precision"],
                    "precision_lo": plo,
                    "precision_hi": phi,
                    "specificity": c["specificity"],
                    "oe_ratio": cases / p[m].sum(),
                    "reliability": "insufficient (< 20 cases): no conclusion"
                    if cases < 20
                    else ("low (20-49 cases)" if cases < 50 else "adequate"),
                }
            )
    return pd.DataFrame(rows)


def permutation_importance(d, folds, n_repeats=5):
    """Per INPUT FIELD (all its one-hot columns move together): drop in AP and rise in log-loss when the field is
    shuffled in the validation fold of the final_v1 configuration; repetition-0 folds. Predictive contribution only:
    not causal, and correlated fields share credit."""
    y = d["lung_cancer"].to_numpy()
    fields = C.input_fields("reduced")
    rng = np.random.default_rng(C.SEED)
    rows = []
    for k, (tr, va) in enumerate(folds):
        pipe = make("lr_unweighted").fit(d.iloc[tr], y[tr])
        X = d.iloc[va].copy()
        base = prob_metrics(y[va], pipe.predict_proba(X)[:, 1])
        for f in fields:
            for r in range(n_repeats):
                Xp = X.copy()
                Xp[f] = rng.permutation(Xp[f].to_numpy())
                pm = prob_metrics(y[va], pipe.predict_proba(Xp)[:, 1])
                rows.append(
                    {
                        "field": f,
                        "fold": k,
                        "repeat": r,
                        "ap_drop": base["ap"] - pm["ap"],
                        "logloss_increase": pm["log_loss"] - base["log_loss"],
                    }
                )
    df = pd.DataFrame(rows)
    return (
        df.groupby("field")
        .agg(
            ap_drop_mean=("ap_drop", "mean"),
            ap_drop_sd=("ap_drop", "std"),
            logloss_increase_mean=("logloss_increase", "mean"),
            logloss_increase_sd=("logloss_increase", "std"),
        )
        .sort_values("ap_drop_mean", ascending=False)
        .reset_index()
    )


def summarise(fm):
    keys = [
        "ap",
        "roc_auc",
        "log_loss",
        "brier",
        "oe_ratio",
        "cal_intercept",
        "cal_slope",
        "mean_p",
        *[
            f"{op}_{m}"
            for op in ("fixed_0.5", FROZEN_THRESHOLD_NAME, "max_f1")
            for m in (
                "recall",
                "precision",
                "f1",
                "specificity",
                "balanced_accuracy",
                "mcc",
                "accuracy",
                "flagged_pct",
            )
        ],
        "fit_s",
    ]
    ref = fm[fm["strategy"] == "lr_unweighted"].set_index(["rep", "fold"])
    rows = []
    for s, g in fm.groupby("strategy", sort=False):
        r = {"strategy": s, "family": STRATEGIES[s][0], "description": STRATEGIES[s][1], "folds": len(g)}
        r["prevalence_mean"] = g["prevalence"].mean()
        for k in keys:
            if k in g and g[k].notna().any():
                r[f"{k}_mean"], r[f"{k}_sd"] = g[k].mean(), g[k].std(ddof=1)
                r[f"{k}_min"], r[f"{k}_max"] = g[k].min(), g[k].max()
        r["ap_sd_of_rep_means"] = g.groupby("rep")["ap"].mean().std(ddof=1)
        gi = g.set_index(["rep", "fold"])
        dap, dll = (gi["ap"] - ref["ap"]).dropna(), (gi["log_loss"] - ref["log_loss"]).dropna()
        r |= {
            "ap_diff_vs_lr_unweighted_mean": dap.mean(),
            "ap_folds_higher_than_lr_unweighted": int((dap > 0).sum()),
            "logloss_diff_vs_lr_unweighted_mean": dll.mean(),
            "logloss_folds_lower_than_lr_unweighted": int((dll < 0).sum()),
        }
        rows.append(r)
    return pd.DataFrame(rows)


def paired_corrected(fm, n_test_over_n_train=0.25):
    """Paired difference vs lr_unweighted per strategy, with the Nadeau & Bengio (2003) corrected repeated-CV interval:
    var(mean diff) = (1/J + n_test/n_train) * s^2 over J = 25 fold differences (5 folds x 5 repetitions), t with J-1
    df. Repeated folds share rows, so the naive s^2/J would be far too small. Conditional on this sample, unweighted,
    no survey design."""
    from scipy import stats

    ref = fm[fm["strategy"] == "lr_unweighted"].set_index(["rep", "fold"])
    rows = []
    for s_, g in fm.groupby("strategy", sort=False):
        if s_ in ("lr_unweighted", "uspstf_proxy_rule", "majority"):
            continue
        g = g.set_index(["rep", "fold"])
        row = {"strategy": s_, "folds": len(g)}
        for m, better in (("ap", 1), ("log_loss", -1)):
            d = (g[m] - ref[m]).dropna()
            j = len(d)
            se = d.std(ddof=1) * np.sqrt(1 / j + n_test_over_n_train)
            t = stats.t.ppf(0.975, j - 1)
            reps = d.groupby(level="rep").mean()
            row |= {
                f"{m}_diff_mean": d.mean(),
                f"{m}_nb_lo": d.mean() - t * se,
                f"{m}_nb_hi": d.mean() + t * se,
                f"{m}_folds_better": int((better * d > 0).sum()),
                f"{m}_reps_better": int((better * reps > 0).sum()),
            }
        rows.append(row)
    return pd.DataFrame(rows)


def reliability_table(y, preds):
    rows = []
    for (name, rep), p in preds.items():
        if rep != 0 or name == "majority":
            continue
        for b in metrics.reliability(y, p, bins=10):
            rows.append({"strategy": name, **b})
    return pd.DataFrame(rows)


LABELS = {
    "lr_unweighted": "LR, unweighted (final_v1)",
    "lr_w5": "LR, case weight 5",
    "lr_w20": "LR, case weight 20",
    "lr_balanced": "LR, balanced weights",
    "lr_balanced_sigmoid": "LR, balanced + sigmoid",
    "lr_ros_1to1": "LR + oversampling 1:1",
    "lr_rus_1to10": "LR + undersampling 10:1",
    "rf": "Random forest",
    "rf_balanced": "RF, balanced class weights",
    "xgb": "XGBoost",
    "xgb_spw_sqrt": "XGBoost, weight sqrt(ratio)",
    "xgb_spw_full": "XGBoost, weight = ratio",
    "xgb_sigmoid": "XGBoost + sigmoid",
    "xgb_isotonic": "XGBoost + isotonic",
    "lr_reduced_regional": "LR + regional (ablation)",
}


def figures(summary, sweep, rel, perm):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig_dir = OUT / "figures"
    fig_dir.mkdir(parents=True, exist_ok=True)
    s = summary[summary["strategy"].isin(LABELS)].sort_values("ap_mean")
    lab = s["strategy"].map(LABELS)
    from matplotlib.ticker import FixedLocator, NullFormatter, ScalarFormatter

    fig, ax = plt.subplots(1, 2, figsize=(9, 5.4), sharey=True)
    ax[0].errorbar(s["ap_mean"], lab, xerr=s["ap_sd"], fmt="o", color="#1f4e79")
    prev = summary["prevalence_mean"].iloc[0]
    ax[0].axvline(prev, ls=":", color="grey")
    ax[0].text(
        prev + 0.0006,
        0.5,
        "no-skill AP (prevalence)",
        rotation=90,
        va="center",
        color="grey",
        transform=ax[0].get_xaxis_transform(),
    )
    ax[0].set_xlabel("average precision (mean ± SD over 25 folds)")
    ax[1].errorbar(s["cal_slope_mean"], lab, xerr=s["cal_slope_sd"], fmt="o", color="#8a3b12")
    ax[1].axvline(1, ls=":", color="grey")
    ax[1].set_xscale("log")
    ax[1].xaxis.set_major_locator(FixedLocator([0.6, 0.7, 0.8, 0.9, 1.0, 1.2]))
    ax[1].xaxis.set_major_formatter(ScalarFormatter())
    ax[1].xaxis.set_minor_formatter(NullFormatter())
    ax[1].set_xlabel("calibration slope (1 = ideal; log scale)")
    fig.suptitle("Rare-event strategies, training rows only (final_v1 folds)")
    fig.tight_layout()
    fig.savefig(fig_dir / "strategies_ap_calibration.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.2))
    sw = sweep[sweep["threshold"] < 0.2]
    ax.plot(sw["threshold"], sw["recall"], "o-", label="recall")
    ax.plot(sw["threshold"], sw["precision"], "o-", label="precision")
    ax.plot(sw["threshold"], sw["flagged_pct"] / 100, "o-", label="share flagged")
    t = sweep.loc[sweep["frozen_operating_point"] == FROZEN_THRESHOLD_NAME, "threshold"].iloc[0]
    ax.axvline(t, ls="--", color="grey", label=f"frozen threshold {t:.4f}")
    ax.set_xscale("log")
    ax.set_xlabel("threshold (log scale)")
    ax.set_title("final_v1 primary model, training out-of-fold predictions")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "threshold_sweep.png", dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.6, 5.6))
    for name in ("lr_unweighted", "lr_balanced", "lr_balanced_sigmoid", "lr_ros_1to1", "rf_balanced", "xgb_spw_full"):
        r = rel[rel["strategy"] == name]
        r = r[r["observed"] > 0]
        ax.plot(r["mean_p"], r["observed"], "o-", label=LABELS[name])
    lo, hi = 1e-4, 1.0  # log-log so that the ~70-fold shift of the weighted strategies stays on the plot
    ax.plot([lo, hi], [lo, hi], ":", color="grey", label="perfect calibration")
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(lo, hi)
    ax.set_ylim(lo, hi)
    ax.set_xlabel("mean predicted probability (decile bins, log scale)")
    ax.set_ylabel("observed proportion (log scale; bins with no case not shown)")
    ax.set_title("Calibration, repetition 0 out-of-fold (training rows)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(fig_dir / "calibration_strategies.png", dpi=130)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    pr = perm.sort_values("ap_drop_mean")
    ax.barh(
        pr["field"].str.replace("_", " ").replace({"smoking status": "smoking (ever/never)"}),
        pr["ap_drop_mean"],
        xerr=pr["ap_drop_sd"],
        color="#1f4e79",
    )
    ax.axvline(0, color="grey", lw=0.8)
    ax.set_xlabel("drop in AP when the field is shuffled (mean ± SD)")
    ax.set_title("Permutation importance, final_v1 configuration (predictive, not causal)")
    fig.tight_layout()
    fig.savefig(fig_dir / "permutation_importance.png", dpi=130)
    plt.close(fig)


def main():
    global RATIO
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--only", nargs="*", help="subset of strategies (for a quick check)")
    ap.add_argument(
        "--paired-only", action="store_true", help="recompute paired_nadeau_bengio.csv from fold_metrics.csv"
    )
    ap.add_argument("--figures-only", action="store_true", help="redraw the figures from the saved CSVs (no fitting)")
    a = ap.parse_args()
    if a.figures_only:  # no data loaded, nothing fitted
        figures(
            *(
                pd.read_csv(OUT / f)
                for f in (
                    "strategy_summary.csv",
                    "threshold_sweep_final_v1.csv",
                    "reliability_rep0.csv",
                    "permutation_importance_final_v1.csv",
                )
            )
        )
        print(f"redrew {OUT / 'figures'}")
        return
    if a.paired_only:  # no data loaded, nothing fitted
        paired_corrected(pd.read_csv(OUT / "fold_metrics.csv")).to_csv(OUT / "paired_nadeau_bengio.csv", index=False)
        print(f"wrote {OUT / 'paired_nadeau_bengio.csv'}")
        return
    t0 = perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    d = data.load_cohort("train")  # training rows only; the loader refuses test rows
    assert (d["split"] == "train").all() and (len(d), int(d["lung_cancer"].sum())) == C.EXPECTED["train"]
    reg = pd.read_csv(C.CLEAN / "nhis_lung_cancer_clean.csv", usecols=["person_id", *REGIONAL])
    d = d.merge(reg, on="person_id", how="left", validate="one_to_one")
    assert d[REGIONAL].notna().all().all(), "regional join incomplete"
    y = d["lung_cancer"].to_numpy()
    RATIO = (y == 0).sum() / (y == 1).sum()
    folds = cv.folds_for("all")  # identical to final_v1 CV folds
    names = a.only or list(STRATEGIES)
    tasks = [(n, rep, k, tr, va) for n in names for rep, fl in folds.items() for k, (tr, va) in enumerate(fl)]
    print(f"{len(tasks)} outer-fold tasks", flush=True)
    regional = d[REGIONAL].to_numpy(float)
    res = Parallel(n_jobs=a.workers, verbose=5)(delayed(outer_task)(*t, regional, RATIO) for t in tasks)
    fm = pd.DataFrame([r for r, _ in res])
    preds = {}
    for _, (name, rep, va, p) in res:
        preds.setdefault((name, rep), np.full(len(y), np.nan))[va] = p

    rule = uspstf_proxy(d)
    for rep, fl in folds.items():  # comparator rule on the same folds (nothing fitted; no probabilities)
        for k, (_, va) in enumerate(fl):
            row = {"strategy": "uspstf_proxy_rule", "rep": rep, "fold": k, "n": len(va), "cases": int(y[va].sum())}
            row |= {f"{FROZEN_THRESHOLD_NAME}_{m}": v for m, v in decision_metrics(y[va], rule[va]).items()}
            row["prevalence"] = y[va].mean()
            fm = pd.concat([fm, pd.DataFrame([row])], ignore_index=True)
    STRATEGIES["uspstf_proxy_rule"] = ("baseline", "age 50-80 and ever smoked (fixed rule; decisions only)")
    fm.to_csv(OUT / "fold_metrics.csv", index=False)
    summary = summarise(fm)
    summary.to_csv(OUT / "strategy_summary.csv", index=False)
    paired_corrected(fm).to_csv(OUT / "paired_nadeau_bengio.csv", index=False)
    rel = reliability_table(y, preds)
    rel.to_csv(OUT / "reliability_rep0.csv", index=False)

    oof = pd.read_csv(
        C.RESULTS / "cv" / "oof_all.csv.gz", usecols=["person_id", *[f"logreg_reduced_rep{r}" for r in range(5)]]
    )
    assert (oof["person_id"].to_numpy() == d["person_id"].to_numpy()).all(), "OOF rows out of order"
    frozen = json.loads((C.MODELS / "lr_reduced.json").read_text())["thresholds"]
    sweep = threshold_sweep(oof, y, frozen)
    sweep.to_csv(OUT / "threshold_sweep_final_v1.csv", index=False)
    sub = subgroups(d, oof, frozen[FROZEN_THRESHOLD_NAME])
    sub.to_csv(OUT / "subgroups_final_v1.csv", index=False)
    perm = permutation_importance(d, folds[0])
    perm.to_csv(OUT / "permutation_importance_final_v1.csv", index=False)
    figures(summary, sweep, rel, perm)

    import imblearn
    import sklearn
    import xgboost

    (OUT / "run.json").write_text(
        json.dumps(
            {
                "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                "script": "scripts/rare_event_study.py",
                "rows": int(len(y)),
                "cases": int(y.sum()),
                "test_rows_used": 0,
                "cohort_sha256": data.file_sha256(C.COHORT_FILE),
                "folds": "final_v1 CV folds: 5 participant-grouped stratified folds x 5 repetitions (seeds 42-46)",
                "inner_threshold_folds": C.CV["inner_splits"],
                "lr_C": LR_C,
                "seed": C.SEED,
                "neg_pos_ratio": RATIO,
                "strategies": STRATEGIES,
                "smote": "not run: 10 of 11 inputs are categorical (see module docstring)",
                "threshold_rules": "recall_0.60 = highest inner-OOF threshold with recall >= 0.60; max_f1 = highest "
                "inner-OOF threshold maximising F1; fixed_0.5 = reference",
                "versions": {
                    "python": sys.version.split()[0],
                    "platform": platform.platform(),
                    "numpy": np.__version__,
                    "pandas": pd.__version__,
                    "scikit-learn": sklearn.__version__,
                    "xgboost": xgboost.__version__,
                    "imbalanced-learn": imblearn.__version__,
                },
                "wall_s": round(perf_counter() - t0, 1),
            },
            indent=2,
        )
    )
    print(f"done in {perf_counter() - t0:.0f} s -> {OUT}")


if __name__ == "__main__":
    main()
