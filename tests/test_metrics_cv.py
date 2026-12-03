"""Metrics, threshold rules, calibration and leakage checks of the CV engine."""
import numpy as np
import pytest

from lung_cancer_pipeline import cv, data, metrics


def test_ap_and_roc_auc_known_case():
    r = metrics.ranking(np.array([0, 0, 1, 1]), np.array([0.1, 0.4, 0.35, 0.8]))
    assert r["ap"] == pytest.approx(0.8333333, abs=1e-6) and r["roc_auc"] == pytest.approx(0.75)


def test_no_skill_ap_equals_prevalence_under_imbalance():
    y = np.r_[np.ones(4), np.zeros(996)]
    r = metrics.ranking(y, np.full(1000, 0.3))
    assert r["ap"] == pytest.approx(0.004) and r["roc_auc"] == pytest.approx(0.5)
    acc = (np.zeros(1000) == y).mean()                     # "always no" is 99.6% accurate and useless
    assert acc == pytest.approx(0.996)


def test_confusion_totals_and_undefined_precision():
    y = np.array([1, 0, 1, 0, 0, 0])
    c = metrics.confusion(y, np.array([1, 1, 0, 0, 0, 0]))
    assert c["tp"] + c["fp"] + c["fn"] + c["tn"] == 6 and (c["tp"], c["fp"], c["fn"], c["tn"]) == (1, 1, 1, 3)
    assert c["precision"] == 0.5 and c["recall"] == 0.5 and c["specificity"] == 0.75
    nobody = metrics.confusion(y, np.zeros(6, int))
    assert np.isnan(nobody["precision"]) and nobody["recall"] == 0 and nobody["f1"] == 0


def test_threshold_rules():
    y = np.array([0, 1, 0, 1, 1, 0, 0, 0, 0, 0])
    p = np.array([0.9, 0.8, 0.7, 0.6, 0.5, 0.4, 0.3, 0.2, 0.1, 0.05])
    t = metrics.thresholds(y, p, workload=0.3, recall_target=0.6)
    assert t["fixed_0.5"] == 0.5
    assert t["recall_0.60"] == 0.6                           # highest threshold reaching 2 of 3 cases
    assert metrics.confusion(y, (p >= t["recall_0.60"]).astype(int))["recall"] >= 0.6
    assert t["matched_workload"] == 0.7 and (p >= 0.7).mean() >= 0.3
    # F1 at 0.8 (1 of 2 flagged, 1 of 3 cases) = 0.4; at 0.5 (3 of 5, 3 of 3) = 0.75 = best
    assert t["max_f1"] == 0.5


def test_max_f1_ties_go_to_the_higher_threshold():
    y = np.array([1, 0, 1, 0])
    p = np.array([0.9, 0.8, 0.7, 0.1])
    # threshold 0.9: P=1,R=.5,F1=.667 ; 0.7: P=.667,R=1,F1=.8 -> unique best 0.7
    assert metrics.thresholds(y, p)["max_f1"] == 0.7
    y2, p2 = np.array([1, 0, 0, 1]), np.array([0.9, 0.8, 0.7, 0.6])
    # 0.9: P=1, R=.5, F1=.667 ; 0.6: P=.5, R=1, F1=.667 -> exact tie -> the higher threshold 0.9
    assert metrics.thresholds(y2, p2)["max_f1"] == 0.9


def test_calibration_slope_and_intercept():
    rng = np.random.default_rng(0)
    lp = rng.normal(-4, 1.2, 200_000)
    p = 1 / (1 + np.exp(-lp))
    y = (rng.uniform(size=len(p)) < p).astype(int)
    c = metrics.calibration(y, p)
    assert abs(c["cal_slope"] - 1) < 0.05 and abs(c["cal_intercept"]) < 0.05 and abs(c["oe_ratio"] - 1) < 0.05
    too_extreme = 1 / (1 + np.exp(-(2 * lp + 4)))           # logits doubled -> slope about 0.5
    assert metrics.calibration(y, too_extreme)["cal_slope"] == pytest.approx(0.5, abs=0.05)
    assert c["scaled_brier"] > 0


def test_bootstrap_intervals():
    rng = np.random.default_rng(1)
    y = (rng.uniform(size=2000) < 0.05).astype(int)
    p = np.clip(0.05 + 0.1 * y + rng.normal(0, 0.05, 2000), 0, 1)
    stat = lambda i: metrics.ranking(y[i], p[i])["ap"]  # noqa: E731
    lo, hi = metrics.bootstrap(y, stat, 200, 0)
    assert lo <= metrics.ranking(y, p)["ap"] <= hi
    strata, psu = np.repeat(np.arange(10), 200), np.repeat(np.arange(100), 20)
    lo2, hi2 = metrics.bootstrap(y, stat, 200, 0, strata=strata, clusters=psu)
    assert lo2 <= hi2


def test_outer_fold_uses_no_validation_labels(synthetic, monkeypatch):
    """Changing the labels of the outer-validation rows must not change C, thresholds or validation scores."""
    d = synthetic.reset_index(drop=True)
    y = d["lung_cancer"].to_numpy()
    tr, va = data.grouped_folds(y, d["participant"].to_numpy(), 5, 42)[0]
    flipped = d.copy()
    flipped.loc[va, "lung_cancer"] = 1 - flipped.loc[va, "lung_cancer"]
    monkeypatch.setattr(cv, "_train", lambda cohort: d)
    a = cv.outer_task("all", "logreg", "reduced", 0, 0, tr, va)
    monkeypatch.setattr(cv, "_train", lambda cohort: flipped)
    b = cv.outer_task("all", "logreg", "reduced", 0, 0, tr, va)
    assert a["C"] == b["C"] and a["thresholds"] == b["thresholds"]
    assert np.array_equal(a["p"], b["p"])


def test_outer_task_rejects_overlapping_rows(synthetic, monkeypatch):
    d = synthetic.reset_index(drop=True)
    monkeypatch.setattr(cv, "_train", lambda cohort: d)
    idx = np.arange(len(d))
    with pytest.raises(AssertionError):
        cv.outer_task("all", "logreg", "age_only", 0, 0, idx[:3500], idx[3000:])   # rows 3000-3499 in both
