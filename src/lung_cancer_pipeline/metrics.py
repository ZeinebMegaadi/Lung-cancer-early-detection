"""Evaluation: ranking, calibration, operating points, threshold rules, bootstrap.

Three different questions, never mixed:
  ranking      AP, ROC-AUC                      (are cases scored above non-cases?)
  calibration  O/E, intercept, slope, Brier     (do the probabilities match observed frequencies?)
  operating    confusion counts at a threshold  (what happens if we flag adults above a cut-off?)
"""

import numpy as np
import statsmodels.api as sm
from sklearn.metrics import average_precision_score, confusion_matrix, precision_recall_curve, roc_auc_score

from . import config as C
from .model import logit


def ranking(y, p, w=None):
    """AP = sklearn average_precision_score (step-wise; no-skill value = prevalence) and ROC-AUC."""
    return {
        "ap": average_precision_score(y, p, sample_weight=w),
        "roc_auc": roc_auc_score(y, p, sample_weight=w),
        "prevalence": float(np.average(y, weights=w)),
    }


def calibration(y, p):
    """O/E = observed cases / sum of predicted probabilities. Intercept = calibration-in-the-large (logistic model
    with logit(p) as offset; 0 is ideal). Slope = coefficient of logit(p) (1 is ideal; < 1 means too extreme).
    Scaled Brier = 1 - Brier / Brier of always predicting the prevalence (0 = no better than the prevalence)."""
    y, p = np.asarray(y, float), np.asarray(p, float)
    lp = logit(p)
    prev = y.mean()
    brier = float(np.mean((p - y) ** 2))
    ref = prev * (1 - prev)
    intercept = sm.GLM(y, np.ones((len(y), 1)), family=sm.families.Binomial(), offset=lp).fit().params[0]
    slope = sm.GLM(y, sm.add_constant(lp), family=sm.families.Binomial()).fit().params[1]
    return {
        "oe_ratio": y.sum() / p.sum(),
        "mean_p": p.mean(),
        "cal_intercept": float(intercept),
        "cal_slope": float(slope),
        "brier": brier,
        "brier_ref": ref,
        "scaled_brier": 1 - brier / ref,
    }


def confusion(y, flag, w=None):
    """Counts and rates of a 0/1 decision. Precision is NaN when nobody is flagged (not 0)."""
    tn, fp, fn, tp = confusion_matrix(y, flag, labels=[0, 1], sample_weight=w).ravel()
    div = lambda a, b: a / b if b else np.nan  # noqa: E731
    prec, rec = div(tp, tp + fp), div(tp, tp + fn)
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "n_flagged": tp + fp,
        "flagged_pct": 100 * div(tp + fp, tn + fp + fn + tp),
        "precision": prec,
        "recall": rec,
        "specificity": div(tn, tn + fp),
        "f1": div(2 * prec * rec, prec + rec) if tp else 0.0,
    }


def thresholds(y, p, workload=None, recall_target=C.RECALL_TARGET):
    """Operating thresholds from TRAINING-SIDE predictions only (inner or out-of-fold). Flag = score >= threshold.
    fixed_0.5         reference
    max_f1            highest F1; ties -> the higher threshold
    recall_0.60       the highest threshold whose recall >= recall_target
    matched_workload  the highest threshold flagging >= `workload` (a fraction) of these rows
    """
    prec, rec, thr = precision_recall_curve(y, p)
    prec, rec = prec[:-1], rec[:-1]
    f1 = np.divide(2 * prec * rec, prec + rec, out=np.zeros_like(prec), where=(prec + rec) > 0)
    out = {
        "fixed_0.5": 0.5,
        "max_f1": float(thr[np.isclose(f1, f1.max(), rtol=0, atol=1e-12)].max()),
        f"recall_{recall_target:.2f}": float(thr[rec >= recall_target].max()),
    }
    if workload is not None:
        out["matched_workload"] = float(np.sort(p)[::-1][int(np.ceil(workload * len(p))) - 1])
    return out


def reliability(y, p, bins=10):
    """Observed vs mean predicted per quantile bin of p (for calibration plots)."""
    edges = np.unique(np.quantile(p, np.linspace(0, 1, bins + 1)))
    idx = np.clip(np.searchsorted(edges, p, side="right") - 1, 0, len(edges) - 2)
    return [
        {
            "bin": b,
            "n": int((idx == b).sum()),
            "mean_p": float(p[idx == b].mean()),
            "observed": float(np.asarray(y)[idx == b].mean()),
            "cases": int(np.asarray(y)[idx == b].sum()),
        }
        for b in range(len(edges) - 1)
        if (idx == b).any()
    ]


def bootstrap(y, stat, n, seed, strata=None, clusters=None):
    """Percentile 95% interval of stat(index) over n resamples.
    Row bootstrap (clusters=None): cases and non-cases resampled separately (keeps the case count fixed).
    Cluster bootstrap: PSUs resampled with replacement within each stratum (NHIS design), all rows of a drawn PSU
    kept. Both treat the fitted model as fixed: they describe test-sample variability only."""
    rng = np.random.default_rng(seed)
    y = np.asarray(y)
    vals = []
    if clusters is None:
        pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
        for _ in range(n):
            vals.append(stat(np.concatenate([rng.choice(pos, len(pos)), rng.choice(neg, len(neg))])))
    else:
        rows_of = {}
        for i, (s, c) in enumerate(zip(strata, clusters, strict=True)):
            rows_of.setdefault(s, {}).setdefault(c, []).append(i)
        groups = [[np.array(r) for r in cl.values()] for cl in rows_of.values()]
        for _ in range(n):
            idx = [g[j] for g in groups for j in rng.integers(0, len(g), len(g))]
            idx = np.concatenate(idx)
            if y[idx].sum() == 0:
                continue
            vals.append(stat(idx))
    vals = np.asarray(vals, float)
    return float(np.nanpercentile(vals, 2.5)), float(np.nanpercentile(vals, 97.5))
