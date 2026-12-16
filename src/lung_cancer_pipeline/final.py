"""Final models (training rows only) and the single held-out test evaluation.

train(): for each pre-specified model, the SAME procedure the CV evaluated, applied once to all 111,565 training rows:
  C (logistic regression) by 5-fold grouped CV log-loss (the rep-0 folds), thresholds on those out-of-fold (OOF) predictions,
  one final fit on all training rows, saved as a verified skops artifact with its manifest.
evaluate_test(): applies the frozen artifacts and their frozen thresholds to the 27,962 test rows ONCE. Nothing is
  selected or changed from the result; a second run is refused.
"""

import json
import logging
import platform
import sys
from datetime import UTC, datetime
from time import perf_counter

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.metrics import log_loss
from threadpoolctl import threadpool_limits

from . import __version__, artifacts, data, metrics
from . import config as C
from .model import build, feature_names, uspstf_proxy

log = logging.getLogger("lcp.final")
FINAL_OUT, TEST_OUT = C.RESULTS / "final", C.RESULTS / "test"
# name, model, feature set, role (pre-specified before the test evaluation)
FINAL_MODELS = [
    ("lr_reduced", "logreg", "reduced", "primary"),
    ("lr_full", "logreg", "full", "sensitivity"),
    ("xgb_reduced", "xgb", "reduced", "sensitivity"),
]
PRIMARY_NAME = "lr_reduced"
OP = C.PRIMARY["operating_point"]
LIMITATIONS = [
    "Outcome = self-reported LIFETIME history of a lung-cancer diagnosis in a cross-sectional survey; cases are "
    "prevalent survivors (median 3 years after diagnosis); not incident or future cancer.",
    "Features are measured at interview, after most diagnoses; reverse causation and survivor bias are possible even "
    "for the reduced feature set (age and smoking status are reported at interview).",
    "Probabilities are on the unweighted NHIS sample scale (0.41% prevalence), not the US population (about 0.31%).",
    "Validated only internally (grouped CV) and on one held-out split of the same survey; no external or prospective "
    "validation; not a diagnostic, screening or early-detection tool.",
    "The comparator is a USPSTF-age/ever-smoking PROXY (age 50-80 and ever smoked), not USPSTF eligibility.",
]


def _versions():
    import sklearn  # noqa: E401
    import skops
    import statsmodels

    v = {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "scikit-learn": sklearn.__version__,
        "skops": skops.__version__,
        "statsmodels": statsmodels.__version__,
        "lung_cancer_pipeline": __version__,
    }
    try:
        import xgboost

        v["xgboost"] = xgboost.__version__
    except ImportError:
        pass
    return v


def _fit_predict(model, fs, c, d, y, tr, va):
    with threadpool_limits(1):
        return build(model, fs, c or 1.0).fit(d.iloc[tr], y[tr]).predict_proba(d.iloc[va])[:, 1]


def train(workers=16):
    t0 = perf_counter()
    FINAL_OUT.mkdir(parents=True, exist_ok=True)
    d = data.load_cohort("train")
    y, g = d["lung_cancer"].to_numpy(), d["participant"].to_numpy()
    folds = data.grouped_folds(y, g, C.CV["final_selection_splits"], C.SEED)
    workload = float(uspstf_proxy(d).mean())
    cv_summary = pd.read_csv(C.RESULTS / "cv" / "summary.csv") if (C.RESULTS / "cv" / "summary.csv").exists() else None
    cv_ops = (
        pd.read_csv(C.RESULTS / "cv" / "operating_summary.csv")
        if (C.RESULTS / "cv" / "operating_summary.csv").exists()
        else None
    )
    rows, thr_rows, transfer_rows, oof_cols = [], [], [], {}
    for name, model, fs, role in FINAL_MODELS:
        grid = C.LR_C_GRID if model == "logreg" else [None]
        tasks = [(c, k) for c in grid for k in range(len(folds))]
        preds = Parallel(n_jobs=min(workers, len(tasks)))(
            delayed(_fit_predict)(model, fs, c, d, y, *folds[k]) for c, k in tasks
        )
        oof = {c: np.full(len(y), np.nan) for c in grid}
        ap, ll = {c: [] for c in grid}, {c: [] for c in grid}
        for (c, k), p in zip(tasks, preds, strict=True):
            oof[c][folds[k][1]] = p
            ap[c].append(metrics.ranking(y[folds[k][1]], p)["ap"])
            ll[c].append(log_loss(y[folds[k][1]], p, labels=[0, 1]))
        best = min(grid, key=lambda c: (np.mean(ll[c]), c or 0))  # config.C_SELECTION
        p_oof = oof[best]
        thr = metrics.thresholds(y, p_oof, workload)
        pipe = build(model, fs, best or 1.0).fit(d, y)
        p_fit = pipe.predict_proba(d)[:, 1]
        oof_cols[name] = p_oof
        for op, t in thr.items():  # does the OOF threshold keep its meaning after refitting?
            o, f = metrics.confusion(y, (p_oof >= t).astype(int)), metrics.confusion(y, (p_fit >= t).astype(int))
            transfer_rows.append(
                {
                    "model": name,
                    "operating_point": op,
                    "threshold": t,
                    "oof_flagged_pct": o["flagged_pct"],
                    "oof_recall": o["recall"],
                    "oof_precision": o["precision"],
                    "refit_insample_flagged_pct": f["flagged_pct"],
                    "refit_insample_recall": f["recall"],
                    "refit_insample_precision": f["precision"],
                    "oof_score_quantile": float((p_oof < t).mean()),
                    "refit_score_quantile": float((p_fit < t).mean()),
                }
            )
            thr_rows.append(
                {"model": name, "operating_point": op, "threshold": t, "primary": name == PRIMARY_NAME and op == OP}
            )
        cv_row = {}
        if cv_summary is not None:
            s = cv_summary[(cv_summary["cohort"] == "all") & (cv_summary["analysis"] == f"{model}_{fs}")].iloc[0]
            cv_row = {
                k: float(s[k])
                for k in (
                    "ap_mean",
                    "ap_sd",
                    "roc_auc_mean",
                    "roc_auc_sd",
                    "cal_slope_mean",
                    "cal_intercept_mean",
                    "oe_ratio_mean",
                    "scaled_brier_mean",
                    "prevalence_mean",
                )
            }
            if cv_ops is not None:
                o = cv_ops[
                    (cv_ops["cohort"] == "all")
                    & (cv_ops["analysis"] == f"{model}_{fs}")
                    & (cv_ops["operating_point"] == OP)
                ].iloc[0]
                cv_row |= {
                    f"{OP}_{k}": float(o[f"{k}_mean"]) for k in ("recall", "precision", "flagged_pct", "specificity")
                }
        manifest = {
            "model_name": name,
            "run_version": C.RUN_VERSION,
            "role": role,
            "status": "frozen before the held-out test evaluation",
            "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "model": {
                "type": "logistic regression (L2, unweighted, lbfgs)"
                if model == "logreg"
                else "XGBoost (E1 default, unweighted)",
                "C": best,
                "C_grid": grid if model == "logreg" else None,
                "xgb_params": C.XGB_PARAMS if model == "xgb" else None,
                "C_selection": C.C_SELECTION + " (5 participant-grouped folds of all training rows)",
                "seed": C.SEED,
                "pipeline": [s for s, _ in pipe.steps],
            },
            "feature_set": {
                "name": fs,
                "note": C.FEATURE_SET_NOTES[fs],
                "model_columns": C.FEATURE_SETS[fs],
                "matrix_columns": feature_names(pipe),
            },
            "input_schema": {
                "fields": C.input_fields(fs),
                "age_range": C.AGE_RANGE,
                "categories": {f: C.CATEGORIES[f] for f in C.input_fields(fs) if f != "age"},
                "missing": "categorical: 'Unknown'; age: null (imputed with the training median "
                f"{float(pipe.named_steps['prep'].named_transformers_['age'].statistics_[0])})",
            },
            "training_data": {
                "cohort_file": str(C.COHORT_FILE.relative_to(C.ROOT)),
                "cohort_sha256": data.file_sha256(C.COHORT_FILE),
                "split": "train",
                "rows": int(len(y)),
                "cases": int(y.sum()),
                "prevalence": float(y.mean()),
            },
            "thresholds": thr,
            "operating_point": OP,
            "threshold_policy": f"thresholds chosen on the 5-fold out-of-fold training predictions of this procedure; "
            f"primary operating point '{OP}' = the highest threshold whose OOF recall >= "
            f"{C.RECALL_TARGET} (matched to the proxy's recall); never chosen on test data",
            "cv_evaluation": cv_row,
            "versions": _versions(),
            "limitations": LIMITATIONS,
            "disclaimer": C.DISCLAIMER,
        }
        manifest = artifacts.save(pipe, manifest, C.MODELS, name)
        if model == "logreg":
            lr = pipe.named_steps["model"]
            pd.DataFrame(
                {"column": feature_names(pipe), "coef_per_sd": lr.coef_[0], "odds_ratio_per_sd": np.exp(lr.coef_[0])}
            ).to_csv(FINAL_OUT / f"coefficients_{name}.csv", index=False)
        rows.append(
            {
                "model": name,
                "role": role,
                "feature_set": fs,
                "C": best,
                "model_version": manifest["model_version"],
                "artifact_sha256": manifest["artifact_sha256"],
                "oof_ap_selection_optimistic": np.mean(ap[best]),
                **{f"oof_ap_C={c}": np.mean(v) for c, v in ap.items()},
                **{f"oof_logloss_C={c}": np.mean(v) for c, v in ll.items()},
            }
        )
        log.info(f"{name}: C={best}, thresholds {thr}, saved {manifest['model_version']}")
    pd.DataFrame(rows).to_csv(FINAL_OUT / "final_models.csv", index=False)
    pd.DataFrame(thr_rows).to_csv(FINAL_OUT / "thresholds.csv", index=False)
    pd.DataFrame(transfer_rows).to_csv(FINAL_OUT / "threshold_transfer.csv", index=False)
    pd.DataFrame({"person_id": d["person_id"], "y": y, "fold": _fold_of(folds, len(y)), **oof_cols}).to_csv(
        FINAL_OUT / "oof_final.csv.gz", index=False, float_format="%.8g"
    )
    (FINAL_OUT / "train_run.json").write_text(
        json.dumps(
            {
                "wall_s": round(perf_counter() - t0, 1),
                "proxy_workload_train": workload,
                "versions": _versions(),
                "test_rows_used": 0,
            },
            indent=2,
        )
    )
    log.info(f"final models trained in {perf_counter() - t0:.0f} s -> {C.MODELS}")


def _fold_of(folds, n):
    f = np.full(n, -1)
    for k, (_, va) in enumerate(folds):
        f[va] = k
    return f


# ---------------------------------------------------------------- the single held-out evaluation
def _ci(y, stat, strata, psu):
    return {
        "row": metrics.bootstrap(y, stat, C.BOOTSTRAP, C.SEED),
        "psu": metrics.bootstrap(y, stat, C.BOOTSTRAP, C.SEED, strata=strata, clusters=psu),
    }


def evaluate_test():
    lock = TEST_OUT / "test_run.json"
    if lock.exists():
        raise SystemExit(
            f"{lock} exists: the held-out test set has already been evaluated "
            f"({json.loads(lock.read_text())['evaluated_utc']}). It is evaluated once; delete the "
            "results only if you deliberately accept a second look at the test set, and document it."
        )
    t0 = perf_counter()
    loaded = {name: artifacts.load(C.MODELS, name) for name, *_ in FINAL_MODELS}
    TEST_OUT.mkdir(parents=True, exist_ok=True)
    d = data.load_cohort("test", allow_test=True)
    assert (d["split"] == "test").all() and (len(d), int(d["lung_cancer"].sum())) == C.EXPECTED["test"]
    train_ids = set(data.load_cohort("train")["participant"])
    assert not train_ids & set(d["participant"]), "participant in both training and test"
    y, w = d["lung_cancer"].to_numpy(), d["pooled_weight"].to_numpy()
    strata, psu = d["pstrat"].to_numpy(), d["psu"].to_numpy()
    recent = d["dx_group"].isin(["non-case", "le2"]).to_numpy()
    rule = uspstf_proxy(d)
    scores, rows, op_rows = {}, [], []
    for name, (pipe, man) in loaded.items():
        p = pipe.predict_proba(d)[:, 1]
        scores[name] = p
        for subset, m in (("all", np.ones(len(y), bool)), ("recent_le2", recent)):
            if subset == "recent_le2" and name != PRIMARY_NAME:
                continue
            ys, ps, ws = y[m], p[m], w[m]
            r = {
                "model": name,
                "role": man["role"],
                "subset": subset,
                "n": int(m.sum()),
                "cases": int(ys.sum()),
                **metrics.ranking(ys, ps),
                **{f"{k}_w": v for k, v in metrics.ranking(ys, ps, ws).items()},
                **metrics.calibration(ys, ps),
                "model_version": man["model_version"],
            }
            for stat_name, fn in {
                "ap": lambda i: metrics.ranking(ys[i], ps[i])["ap"],
                "roc_auc": lambda i: metrics.ranking(ys[i], ps[i])["roc_auc"],
                "oe_ratio": lambda i: ys[i].sum() / ps[i].sum(),
                "scaled_brier": lambda i: 1 - np.mean((ps[i] - ys[i]) ** 2) / (ys[i].mean() * (1 - ys[i].mean())),
            }.items():
                ci = _ci(ys, fn, strata[m], psu[m])
                r |= {
                    f"{stat_name}_row_lo": ci["row"][0],
                    f"{stat_name}_row_hi": ci["row"][1],
                    f"{stat_name}_psu_lo": ci["psu"][0],
                    f"{stat_name}_psu_hi": ci["psu"][1],
                }
            rows.append(r)
            for op, t in man["thresholds"].items():
                flag = (ps >= t).astype(int)
                c, cw = metrics.confusion(ys, flag), metrics.confusion(ys, flag, ws)
                o = {
                    "model": name,
                    "subset": subset,
                    "operating_point": op,
                    "threshold": t,
                    "primary": name == PRIMARY_NAME and op == man["operating_point"] and subset == "all",
                    **c,
                    "precision_w": cw["precision"],
                    "recall_w": cw["recall"],
                    "flagged_pct_w": cw["flagged_pct"],
                }
                if op != "fixed_0.5":
                    for stat_name in ("recall", "precision"):
                        fn = lambda i, s=stat_name: metrics.confusion(ys[i], flag[i])[s]
                        ci = _ci(ys, fn, strata[m], psu[m])
                        o |= {
                            f"{stat_name}_row_lo": ci["row"][0],
                            f"{stat_name}_row_hi": ci["row"][1],
                            f"{stat_name}_psu_lo": ci["psu"][0],
                            f"{stat_name}_psu_hi": ci["psu"][1],
                        }
                op_rows.append(o)
    for subset, m in (("all", np.ones(len(y), bool)), ("recent_le2", recent)):
        c, cw = metrics.confusion(y[m], rule[m]), metrics.confusion(y[m], rule[m], w[m])
        o = {
            "model": "uspstf_proxy",
            "subset": subset,
            "operating_point": "rule",
            **c,
            "precision_w": cw["precision"],
            "recall_w": cw["recall"],
            "flagged_pct_w": cw["flagged_pct"],
        }
        for stat_name in ("recall", "precision"):
            ci = _ci(y[m], lambda i, s=stat_name, mm=m: metrics.confusion(y[mm][i], rule[mm][i])[s], strata[m], psu[m])
            o |= {
                f"{stat_name}_row_lo": ci["row"][0],
                f"{stat_name}_row_hi": ci["row"][1],
                f"{stat_name}_psu_lo": ci["psu"][0],
                f"{stat_name}_psu_hi": ci["psu"][1],
            }
        op_rows.append(o)
    pd.DataFrame(rows).to_csv(TEST_OUT / "test_metrics.csv", index=False)
    pd.DataFrame(op_rows).to_csv(TEST_OUT / "test_operating_points.csv", index=False)
    pd.DataFrame(
        {"person_id": d["person_id"], "y": y, "pooled_weight": w, "dx_group": d["dx_group"], "proxy": rule, **scores}
    ).to_csv(TEST_OUT / "test_predictions.csv.gz", index=False, float_format="%.8g")
    lock.write_text(
        json.dumps(
            {
                "evaluated_utc": datetime.now(UTC).isoformat(timespec="seconds"),
                "artifacts": {
                    n: {"model_version": man["model_version"], "artifact_sha256": man["artifact_sha256"]}
                    for n, (_, man) in loaded.items()
                },
                "rows": int(len(y)),
                "cases": int(y.sum()),
                "recent_subset": {"rows": int(recent.sum()), "cases": int(y[recent].sum())},
                "bootstrap": {
                    "resamples": C.BOOTSTRAP,
                    "seed": C.SEED,
                    "row": "cases and non-cases resampled separately; model fixed",
                    "psu": "PSUs resampled within strata (PSTRAT/PPSU); model fixed",
                },
                "wall_s": round(perf_counter() - t0, 1),
                "note": "single pre-specified evaluation; no model, feature, threshold or setting was changed afterwards",
            },
            indent=2,
        )
    )
    log.info(f"test evaluation done in {perf_counter() - t0:.0f} s -> {TEST_OUT}")
