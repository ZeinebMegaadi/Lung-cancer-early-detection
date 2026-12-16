"""Repeated nested grouped cross-validation on TRAINING rows only.

Design (config.CV): 5 outer folds x 5 repetitions (seeds 42..46; repetition 0 = the E1/E2/E3 folds), participant-
grouped and stratified. Inside every outer fold, 3 inner grouped folds built from the outer-training rows only:
  - logistic regression: C chosen from config.LR_C_GRID by mean inner log-loss (config.C_SELECTION);
  - XGBoost: fixed E1 default (inner fits only produce the training-side predictions for thresholds);
  - thresholds chosen on the inner out-of-fold predictions of the chosen configuration (metrics.thresholds);
  - one refit on the whole outer-training part, scored once on the outer-validation part.
Repeated fold scores share training rows, so they are NOT independent: we report mean, SD, range and the SD of the
five repetition means, and no significance tests.
"""

import json
import logging
import warnings
from functools import lru_cache
from time import perf_counter

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import log_loss
from threadpoolctl import threadpool_limits

from . import config as C
from . import data, metrics
from .model import build, uspstf_proxy

log = logging.getLogger("lcp.cv")
OUT = C.RESULTS / "cv"

# (cohort, model, feature set). 'all' = lifetime-history target (primary); 'recent' = sensitivity cohort.
ANALYSES = [
    ("all", "logreg", "reduced"),
    ("all", "logreg", "full"),
    ("all", "xgb", "reduced"),
    ("all", "xgb", "full"),
    ("all", "logreg", "age_only"),
    ("all", "logreg", "age_smoking"),
    ("recent", "logreg", "reduced"),
    ("recent", "logreg", "full"),
    ("recent", "logreg", "age_smoking"),
]


def name(model, fs):
    return f"{model}_{fs}"


@lru_cache(maxsize=2)
def _train(cohort):
    return data.load_cohort("train", cohort=cohort)


def outer_task(cohort, model, fs, rep, k, tr, va, seed=C.SEED):
    """Everything for one outer fold; only rows tr are used for fitting, selection and thresholds."""
    d = _train(cohort)
    y, g = d["lung_cancer"].to_numpy(), d["participant"].to_numpy()
    inner = [(tr[a], tr[b]) for a, b in data.grouped_folds(y[tr], g[tr], C.CV["inner_splits"], seed)]
    vset = set(va)
    assert all(not (set(a) | set(b)) & vset for a, b in inner), "outer-validation row in an inner fold"
    assert np.array_equal(np.sort(np.concatenate([b for _, b in inner])), np.sort(tr)), (
        "inner folds must partition outer-train"
    )
    grid = C.LR_C_GRID if model == "logreg" else [None]
    caught_all = []
    with threadpool_limits(1), warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        inner_p = {c: np.full(len(y), np.nan) for c in grid}
        inner_ap, inner_ll = {}, {}
        for c in grid:
            aps, lls = [], []
            for a, b in inner:
                p = build(model, fs, c or 1.0, seed).fit(d.iloc[a], y[a]).predict_proba(d.iloc[b])[:, 1]
                inner_p[c][b] = p
                aps.append(metrics.ranking(y[b], p)["ap"])
                lls.append(log_loss(y[b], p, labels=[0, 1]))
            inner_ap[c], inner_ll[c] = float(np.mean(aps)), float(np.mean(lls))
        best = min(grid, key=lambda c: (inner_ll[c], c or 0))  # config.C_SELECTION; ties -> smaller C
        workload = uspstf_proxy(d.iloc[tr]).mean()  # proxy flag rate, training side
        thr = metrics.thresholds(y[tr], inner_p[best][tr], workload)
        p_va = build(model, fs, best or 1.0, seed).fit(d.iloc[tr], y[tr]).predict_proba(d.iloc[va])[:, 1]
        caught_all = sorted({f"{w.category.__name__}: {str(w.message)[:120]}" for w in caught})
    return {
        "cohort": cohort,
        "analysis": name(model, fs),
        "model": model,
        "feature_set": fs,
        "rep": rep,
        "fold": k,
        "C": best,
        "inner_ap": {str(c): v for c, v in inner_ap.items()},
        "inner_ll": {str(c): v for c, v in inner_ll.items()},
        "thresholds": thr,
        "proxy_rate_train": workload,
        "p": p_va,
        "va": va,
        "warnings": "; ".join(caught_all),
    }


def folds_for(cohort):
    d = _train(cohort)
    y, g = d["lung_cancer"].to_numpy(), d["participant"].to_numpy()
    return {rep: data.grouped_folds(y, g, C.CV["outer_splits"], C.SEED + rep) for rep in range(C.CV["repeats"])}


def run(workers=16):
    t0 = perf_counter()
    OUT.mkdir(parents=True, exist_ok=True)
    folds = {c: folds_for(c) for c in ("all", "recent")}
    for c, reps in folds.items():  # every row validated once per repetition; groups not split
        d = _train(c)
        for rep, fl in reps.items():
            seen = np.concatenate([va for _, va in fl])
            assert len(seen) == len(d) == len(set(seen)), f"{c} rep {rep}: rows not validated exactly once"
            for tr, va in fl:
                assert not set(d["participant"].iloc[tr]) & set(d["participant"].iloc[va])
    tasks = [
        (c, m, fs, rep, k, tr, va)
        for c, m, fs in ANALYSES
        for rep, fl in folds[c].items()
        for k, (tr, va) in enumerate(fl)
    ]
    log.info(f"{len(tasks)} outer-fold tasks ({len(ANALYSES)} analyses x {C.CV['repeats']} x {C.CV['outer_splits']})")
    res = Parallel(n_jobs=workers, verbose=0)(delayed(outer_task)(*t) for t in tasks)
    log.info(f"fits done in {perf_counter() - t0:.0f} s")
    fold_rows, op_rows, sel_rows = [], [], []
    oof = {c: {} for c in folds}
    for r in res:
        d = _train(r["cohort"])
        va, p = r["va"], r["p"]
        y, w = d["lung_cancer"].to_numpy()[va], d["pooled_weight"].to_numpy()[va]
        key = {k: r[k] for k in ("cohort", "analysis", "model", "feature_set", "rep", "fold")}
        fold_rows.append(
            {
                **key,
                "n": len(va),
                "cases": int(y.sum()),
                "C": r["C"],
                "warnings": r["warnings"],
                **metrics.ranking(y, p),
                **{f"{k}_w": v for k, v in metrics.ranking(y, p, w).items()},
                **metrics.calibration(y, p),
            }
        )
        sel_rows.append(
            {
                **key,
                "C": r["C"],
                **{f"inner_ap_C={c}": v for c, v in r["inner_ap"].items()},
                **{f"inner_logloss_C={c}": v for c, v in r["inner_ll"].items()},
                **{f"thr_{k}": v for k, v in r["thresholds"].items()},
                "proxy_rate_train": r["proxy_rate_train"],
            }
        )
        for op, t in r["thresholds"].items():
            flag = (p >= t).astype(int)
            cw = metrics.confusion(y, flag, w)
            op_rows.append(
                {
                    **key,
                    "operating_point": op,
                    "threshold": t,
                    **metrics.confusion(y, flag),
                    "precision_w": cw["precision"],
                    "recall_w": cw["recall"],
                    "flagged_pct_w": cw["flagged_pct"],
                }
            )
        oof[r["cohort"]].setdefault(r["analysis"], {}).setdefault(r["rep"], np.full(len(d), np.nan))[va] = p
    for c, reps in folds.items():  # comparator: fixed rule on the same folds (nothing fitted)
        d = _train(c)
        rule = uspstf_proxy(d)
        for rep, fl in reps.items():
            for k, (_, va) in enumerate(fl):
                y, w = d["lung_cancer"].to_numpy()[va], d["pooled_weight"].to_numpy()[va]
                cw = metrics.confusion(y, rule[va], w)
                op_rows.append(
                    {
                        "cohort": c,
                        "analysis": "uspstf_proxy",
                        "model": "rule",
                        "feature_set": "age_smoking",
                        "rep": rep,
                        "fold": k,
                        "operating_point": "rule",
                        "threshold": np.nan,
                        **metrics.confusion(y, rule[va]),
                        "precision_w": cw["precision"],
                        "recall_w": cw["recall"],
                        "flagged_pct_w": cw["flagged_pct"],
                    }
                )
    fm, om, sm = pd.DataFrame(fold_rows), pd.DataFrame(op_rows), pd.DataFrame(sel_rows)
    for df_, f in ((fm, "fold_metrics.csv"), (om, "operating_points.csv"), (sm, "selection.csv")):
        df_.sort_values([c for c in ("cohort", "analysis", "rep", "fold", "operating_point") if c in df_]).to_csv(
            OUT / f, index=False
        )
    for c, by_a in oof.items():  # out-of-fold predictions, one column per analysis x repetition
        d = _train(c)
        cols = {f"{a}_rep{rep}": v for a, reps in by_a.items() for rep, v in sorted(reps.items())}
        fold_cols = {f"fold_rep{rep}": _fold_of(fl, len(d)) for rep, fl in folds[c].items()}
        pd.DataFrame(
            {
                "person_id": d["person_id"],
                "y": d["lung_cancer"],
                "pooled_weight": d["pooled_weight"],
                "proxy": uspstf_proxy(d),
                **fold_cols,
                **cols,
            }
        ).to_csv(OUT / f"oof_{c}.csv.gz", index=False, float_format="%.8g")
    summarise()
    meta = {
        "run_version": C.RUN_VERSION,
        "seed": C.SEED,
        "cv": C.CV,
        "lr_c_grid": C.LR_C_GRID,
        "c_selection": C.C_SELECTION,
        "xgb_params": C.XGB_PARAMS,
        "recall_target": C.RECALL_TARGET,
        "analyses": ANALYSES,
        "feature_sets": C.FEATURE_SETS,
        "feature_set_notes": C.FEATURE_SET_NOTES,
        "cohort_sha256": data.file_sha256(C.COHORT_FILE),
        "tasks": len(tasks),
        "workers": workers,
        "wall_s": round(perf_counter() - t0, 1),
        "fits_with_warnings": int((fm["warnings"] != "").sum()),
        "test_rows_used": 0,
    }
    (OUT / "run_config.json").write_text(json.dumps(meta, indent=2, default=str))
    log.info(f"CV done in {meta['wall_s']} s; {meta['fits_with_warnings']} outer tasks with warnings; outputs in {OUT}")


def _fold_of(fl, n):
    f = np.full(n, -1)
    for k, (_, va) in enumerate(fl):
        f[va] = k
    return f


def _agg(g, cols):
    out = {}
    for c in cols:
        out[f"{c}_mean"], out[f"{c}_sd"] = g[c].mean(), g[c].std(ddof=1)
        out[f"{c}_min"], out[f"{c}_max"] = g[c].min(), g[c].max()
        out[f"{c}_sd_of_rep_means"] = g.groupby("rep")[c].mean().std(ddof=1)
    return out


def summarise():
    """summary.csv (discrimination + calibration), operating_summary.csv, paired.csv, from the saved fold files."""
    fm = pd.read_csv(OUT / "fold_metrics.csv")
    om = pd.read_csv(OUT / "operating_points.csv")
    cols = [
        "ap",
        "roc_auc",
        "ap_w",
        "roc_auc_w",
        "prevalence",
        "oe_ratio",
        "cal_intercept",
        "cal_slope",
        "brier",
        "scaled_brier",
    ]
    rows = []
    for (c, a), g in fm.groupby(["cohort", "analysis"], sort=False):
        rows.append(
            {
                "cohort": c,
                "analysis": a,
                "model": g["model"].iloc[0],
                "feature_set": g["feature_set"].iloc[0],
                "folds": len(g),
                "n_mean": g["n"].mean(),
                "cases_mean": g["cases"].mean(),
                "ap_cv": g["ap"].std(ddof=1) / g["ap"].mean(),
                "C_mode": g["C"].mode().iloc[0] if g["C"].notna().any() else None,
                "C_values": json.dumps(g["C"].value_counts().sort_index().to_dict()),
                **_agg(g, cols),
            }
        )
    pd.DataFrame(rows).to_csv(OUT / "summary.csv", index=False)

    rows = []
    for (c, a, op), g in om.groupby(["cohort", "analysis", "operating_point"], sort=False):
        r0 = g[g["rep"] == 0]
        rows.append(
            {
                "cohort": c,
                "analysis": a,
                "operating_point": op,
                "folds": len(g),
                "threshold_min": g["threshold"].min(),
                "threshold_max": g["threshold"].max(),
                "folds_flagging_nobody": int((g["n_flagged"] == 0).sum()),
                **_agg(g, ["flagged_pct", "precision", "recall", "specificity", "f1", "precision_w", "recall_w"]),
                **{f"rep0_{x}_sum": int(r0[x].sum()) for x in ("tp", "fp", "fn", "tn")},
            }
        )
    pd.DataFrame(rows).to_csv(OUT / "operating_summary.csv", index=False)

    pairs = [
        ("all", "logreg_full", "logreg_reduced"),
        ("all", "xgb_reduced", "logreg_reduced"),
        ("all", "xgb_full", "logreg_full"),
        ("all", "logreg_reduced", "logreg_age_smoking"),
        ("all", "logreg_age_smoking", "logreg_age_only"),
        ("recent", "logreg_full", "logreg_reduced"),
        ("recent", "logreg_reduced", "logreg_age_smoking"),
    ]
    rows = []
    for c, a, b in pairs:
        A = fm[(fm["cohort"] == c) & (fm["analysis"] == a)].set_index(["rep", "fold"])
        B = fm[(fm["cohort"] == c) & (fm["analysis"] == b)].set_index(["rep", "fold"])
        for m in ("ap", "roc_auc", "cal_slope"):
            dlt = (A[m] - B[m]).dropna()
            rows.append(
                {
                    "cohort": c,
                    "a": a,
                    "b": b,
                    "metric": m,
                    "mean_diff": dlt.mean(),
                    "sd_diff": dlt.std(ddof=1),
                    "min_diff": dlt.min(),
                    "max_diff": dlt.max(),
                    "folds_a_higher": int((dlt > 0).sum()),
                    "folds": len(dlt),
                }
            )
    pd.DataFrame(rows).to_csv(OUT / "paired.csv", index=False)
