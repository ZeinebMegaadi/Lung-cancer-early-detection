"""Build the research report:   python docs/report/build.py

1. generated/numbers.tex : every number quoted in the prose, as \\R{key}, read from the saved outputs
   generated/tab_*.tex   : table bodies built from the saved CSVs
2. figures/              : copies of the figures used (sources: results/final_v1/figures, results/modelling/figures,
                           results/figures)
3. pdflatex -> bibtex -> pdflatex x2 -> project_research_report.pdf
4. checks: undefined references/citations, missing \\R keys, overfull boxes, missing figures.
Nothing here computes a result; it only formats what the pipeline saved.
"""
import json
import re
import shutil
import subprocess
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
RES = ROOT / "results" / "final_v1"
HIST = ROOT / "results" / "modelling"
RARE = ROOT / "results" / "rare_event_v1"  # training-only rare-event study (scripts/rare_event_study.py)
EXP2 = ROOT / "results" / "experimental_v2"  # training-only age-spline follow-up (scripts/experimental_v2.py)
EXP3 = ROOT / "results" / "experimental_v3"  # training-only final-report audit follow-up (scripts/experimental_v3.py)
EXP4 = ROOT / "results" / "experimental_v4"  # training-only research-quality follow-up (scripts/experimental_v4.py)
REGISTRY = ROOT / "results" / "registry" / "verified_results.json"  # scripts/build_results_registry.py
GEN, FIGDIR = HERE / "generated", HERE / "figures"
R = {}


MINUS = re.compile(r"(?<![\w$\\-])-(?=\d)")  # a hyphen before a digit that is not a range or a date -> math minus


def minus(s):
    return MINUS.sub("$-$", str(s).replace("-0.00000", "0.00000"))


def put(key, value, fmt="{:.3f}"):
    R[key] = value if isinstance(value, str) else minus(fmt.format(value))


def tex(s):
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def f(x, d=3):
    return "--" if pd.isna(x) else f"{x:.{d}f}"


def write_table(name, rows):
    (GEN / f"tab-{name.replace('_', '-')}.tex").write_text("\n".join(" & ".join(map(minus, r)) + r" \\" for r in rows) + "\n",
                                         encoding="utf-8")


NAMES = {"logreg_age_only": "LR, age only", "logreg_age_smoking": "LR, age + ever-smoking",
         "logreg_reduced": r"\textbf{LR, reduced}", "xgb_reduced": "XGBoost, reduced",
         "logreg_full": "LR, full", "xgb_full": "XGBoost, full", "uspstf_proxy": "USPSTF-age/ever-smoking proxy",
         "lr_reduced": r"\textbf{LR, reduced}", "lr_full": "LR, full", "logreg": "Logistic regression",
         "brf": "Balanced random forest", "xgb": "XGBoost", "dummy": "Prior (no skill)"}
RARE_ORDER = ["majority", "lr_unweighted", "lr_w5", "lr_w20", "lr_balanced", "lr_balanced_sigmoid", "lr_ros_1to1",
              "lr_rus_1to10", "rf", "rf_balanced", "xgb", "xgb_spw_sqrt", "xgb_spw_full", "xgb_sigmoid", "xgb_isotonic",
              "lr_reduced_regional"]
RARE_NAMES = {"majority": "Majority class (prior)", "lr_unweighted": r"\textbf{LR, unweighted (final\_v1)}",
              "lr_w5": "LR, case weight 5", "lr_w20": "LR, case weight 20", "lr_balanced": "LR, balanced weights",
              "lr_balanced_sigmoid": "LR, balanced + sigmoid recal.", "lr_ros_1to1": "LR + oversampling 1:1",
              "lr_rus_1to10": "LR + undersampling 10:1", "rf": "Random forest", "rf_balanced": "Random forest, balanced class weights",
              "xgb": "XGBoost", "xgb_spw_sqrt": r"XGBoost, weight $\sqrt{\mathrm{ratio}}$", "xgb_spw_full": "XGBoost, weight = ratio",
              "xgb_sigmoid": "XGBoost + sigmoid recal.", "xgb_isotonic": "XGBoost + isotonic recal.",
              "lr_reduced_regional": "LR + regional (ablation)"}
OPS = {"recall_0.60": "recall $\\geq$ 0.60", "max_f1": "max F1", "matched_workload": "matched workload",
       "fixed_0.5": "fixed 0.5", "rule": "rule"}


def numbers():
    s = json.loads((ROOT / "data" / "processed" / "cohort_summary.json").read_text())
    tr, te = s["by_split"]["train"], s["by_split"]["test"]
    for k, v in {"nAll": s["rows"], "cAll": s["cases"], "nTrain": tr["rows"], "cTrain": tr["cases"],
                 "nTest": te["rows"], "cTest": te["cases"], "dxLeTwo": s["dx_group_all_cases"]["le2"],
                 "dxGtTwo": s["dx_group_all_cases"]["gt2"], "dxUnk": s["dx_group_all_cases"]["unknown"],
                 "dxLeTwoTrain": tr["dx_group"]["le2"], "dxLeTwoTest": te["dx_group"]["le2"],
                 "dxGtTwoTrain": tr["dx_group"]["gt2"], "dxUnkTrain": tr["dx_group"]["unknown"],
                 "dxGtTwoTest": te["dx_group"]["gt2"], "dxUnkTest": te["dx_group"]["unknown"],
                 "dxUnkNA": s["dx_unknown_not_ascertained"], "dxUnkTop": s["dx_unknown_topcoded_ambiguous"],
                 "dxExact": s["years_since_dx_exact_n"], "dxLeOne": s["years_since_dx_le1"],
                 "dxLeFive": s["years_since_dx_le5"], "multiCancer": s["cases_multiple_cancers"],
                 "nonCasesTrain": tr["dx_group"]["non-case"], "nonCasesTest": te["dx_group"]["non-case"]}.items():
        put(k, f"{v:,}".replace(",", "{,}"))
    put("dxMedian", s["years_since_dx_median"], "{:.0f}")
    put("prevTrainPct", 100 * tr["cases"] / tr["rows"], "{:.2f}")
    put("prevTrain", tr["cases"] / tr["rows"], "{:.4f}")
    put("prevTestPct", 100 * te["cases"] / te["rows"], "{:.2f}")
    put("cohortSha", s["sha256"][:12])
    # cohort_summary.json was regenerated on 2026-12-15 with the current data.cohort_summary rule (10/20); the
    # 2026-12-03 file (7/23) is kept as cohort_summary.superseded_2026-12-03.json. Guard against the stale file:
    assert s["dx_unknown_not_ascertained"] + s["dx_unknown_topcoded_ambiguous"] == s["dx_group_all_cases"]["unknown"]
    assert "dx_unknown_other" in s, "stale cohort_summary.json: regenerate it with data.cohort_summary"
    put("prevAllPct", 100 * s["cases"] / s["rows"], "{:.2f}")
    put("accMajorityPct", 100 * (1 - tr["cases"] / tr["rows"]), "{:.2f}")
    put("trainSharePct", 100 * tr["rows"] / s["rows"], "{:.1f}")
    put("ratioNegPos", (tr["rows"] - tr["cases"]) / tr["cases"], "{:.0f}")
    # midterm population (before the one-row-per-participant correction) and the re-interview rows removed
    cl = pd.read_csv(ROOT / "data" / "clean" / "nhis_lung_cancer_clean.csv", usecols=["lung_cancer"])
    put("nClean", f"{len(cl):,}".replace(",", "{,}"))
    put("cClean", f"{int(cl['lung_cancer'].sum())}")
    put("nReint", f"{len(cl) - s['rows']:,}".replace(",", "{,}"))
    put("cReint", f"{int(cl['lung_cancer'].sum()) - s['cases']}")
    man = json.loads((ROOT / "models" / "final_v1" / "lr_reduced.json").read_text())
    put("thrPrimary", man["thresholds"][man["operating_point"]], "{:.5f}")

    # feature counts (inputs = fields a user answers; matrix = columns after one-hot encoding)
    for m in ("lr_reduced", "lr_full"):
        fs = json.loads((ROOT / "models" / "final_v1" / f"{m}.json").read_text())["feature_set"]
        put(f"nIn-{m}".replace("_", "-"), f"{len(fs['model_columns'])}")
        put(f"nMat-{m}".replace("_", "-"), f"{len(fs['matrix_columns'])}")
    ff = pd.read_csv(ROOT / "data" / "clean" / "final_features.csv")
    put("nMidtermKept", f"{(ff['decision'] == 'KEEP').sum()}")
    put("nMidtermCand", f"{(ff['decision'] != 'NOT A FEATURE').sum()}")
    put("nEOne", f"{json.loads((HIST / 'experiment_config.json').read_text())['feature_sets']['all']['n']}")

    # age-spline follow-up (training rows only; nothing adopted)
    if (EXP2 / "age_spline_summary.csv").exists():
        sp = pd.read_csv(EXP2 / "age_spline_summary.csv").set_index("candidate")
        bands = pd.read_csv(EXP2 / "age_spline_age_bands.csv").set_index(["candidate", "age_band"])
        for cand, key in (("rcs3", "three"), ("rcs4", "four"), ("rcs5", "five")):
            put(f"spline-{key}-lldiff", sp.loc[cand, "log_loss_diff_vs_linear_mean"], "{:+.5f}")
            put(f"spline-{key}-llbetter", f"{int(sp.loc[cand, 'folds_log_loss_better_than_linear'])}")
            put(f"spline-{key}-oe-young", bands.loc[(cand, "18-49"), "oe"], "{:.2f}")
            put(f"spline-{key}-oe-young-lo", bands.loc[(cand, "18-49"), "oe_lo"], "{:.2f}")
            put(f"spline-{key}-oe-young-hi", bands.loc[(cand, "18-49"), "oe_hi"], "{:.2f}")
            put(f"spline-{key}-oe-6574", bands.loc[(cand, "65-74"), "oe"], "{:.2f}")

    # rare-event study (training rows only; final_v1 folds; nothing adopted)
    if (RARE / "strategy_summary.csv").exists():
        rs = pd.read_csv(RARE / "strategy_summary.csv")
        for r in rs.to_dict("records"):  # column names contain dots: dict access, not itertuples
            k = f"rare-{r['strategy']}".replace("_", "-")
            for m, d in (("ap_mean", 4), ("ap_sd", 4), ("roc_auc_mean", 3), ("log_loss_mean", 4), ("cal_slope_mean", 2),
                         ("oe_ratio_mean", 3), ("recall_0.60_recall_mean", 2), ("recall_0.60_precision_mean", 3),
                         ("recall_0.60_flagged_pct_mean", 1), ("fixed_0.5_accuracy_mean", 4),
                         ("fixed_0.5_recall_mean", 2), ("ap_sd_of_rep_means", 4)):
                if not pd.isna(r.get(m)):
                    put(f"{k}-{m}".replace("_", "-").replace(".", ""), r[m], f"{{:.{d}f}}")
        pp = pd.read_csv(RARE / "paired_nadeau_bengio.csv")
        for r in pp.itertuples():
            k = f"rarepair-{r.strategy}".replace("_", "-")
            for m in ("ap", "log_loss"):
                mm = m.replace("_", "")
                for st in ("diff_mean", "nb_lo", "nb_hi"):
                    put(f"{k}-{mm}-{st}".replace("_", "-"), getattr(r, f"{m}_{st}"), "{:+.4f}")
                put(f"{k}-{mm}-folds", f"{getattr(r, f'{m}_folds_better')}")
                put(f"{k}-{mm}-reps", f"{getattr(r, f'{m}_reps_better')}")
        lr_ = pp[pp["strategy"].str.startswith("lr_") & (pp["strategy"] != "lr_reduced_regional")]
        tree = pp[pp["strategy"].str.startswith(("rf", "xgb"))]
        imb = pp[pp["strategy"] != "lr_reduced_regional"]
        put("rare-lr-hi-min", lr_["ap_nb_hi"].min(), "{:+.4f}")
        put("rare-lr-hi-max", lr_["ap_nb_hi"].max(), "{:+.4f}")
        put("rare-tree-hi-max", tree["ap_nb_hi"].max(), "{:+.4f}")
        put("rare-max-folds", f"{imb['ap_folds_better'].max()}")
        put("rare-ap-diff-min", imb["ap_diff_mean"].min(), "{:+.4f}")
        put("rare-ap-diff-max", imb["ap_diff_mean"].max(), "{:+.4f}")
        sw = pd.read_csv(RARE / "threshold_sweep_final_v1.csv")
        for r in sw.itertuples():
            k = "sweep-" + (r.frozen_operating_point if isinstance(r.frozen_operating_point, str) and r.frozen_operating_point
                            else f"{r.threshold:g}").replace("_", "-").replace(".", "")
            put(f"{k}-thr", r.threshold, "{:.4f}")
            for m, d in (("recall", 2), ("precision", 3), ("flagged_pct", 1), ("mcc", 3), ("specificity", 3)):
                put(f"{k}-{m}".replace("_", "-"), getattr(r, m), f"{{:.{d}f}}")
        sg = pd.read_csv(RARE / "subgroups_final_v1.csv")
        for r in sg.itertuples():
            k = f"sub-{r.variable}-{r.level}".replace("_", "-").replace(" ", "-")
            put(f"{k}-cases", f"{r.cases}")
            for m in ("recall", "recall_lo", "recall_hi"):
                if not pd.isna(getattr(r, m)):
                    put(f"{k}-{m}".replace("_", "-"), getattr(r, m), "{:.2f}")
        pi = pd.read_csv(RARE / "permutation_importance_final_v1.csv").set_index("field")
        for fld in pi.index:
            put(f"perm-{fld}".replace("_", "-"), pi.loc[fld, "ap_drop_mean"], "{:.4f}")
        for r in rs.to_dict("records"):  # mean predicted probability relative to observed
            if r["strategy"] not in ("uspstf_proxy_rule",) and not pd.isna(r["oe_ratio_mean"]):
                put(f"rare-{r['strategy']}-inflation".replace("_", "-"), 1 / r["oe_ratio_mean"], "{:.0f}")
        rj = json.loads((RARE / "run.json").read_text())
        put("rare-test-rows-used", f"{rj['test_rows_used']}")
        put("rare-ratio", rj["neg_pos_ratio"], "{:.0f}")
        put("rare-wall", rj["wall_s"] / 60, "{:.0f}")

    # final-report audit follow-up (scripts/experimental_v3.py; training rows only; nothing adopted)
    if (EXP3 / "spec_summary.csv").exists():
        for r in pd.read_csv(EXP3 / "spec_summary.csv").to_dict("records"):
            k = f"vthree-{r['strategy']}".replace("_", "-")
            for m, fmt in (("ap_mean", "{:.4f}"), ("log_loss_mean", "{:.5f}"), ("cal_slope_mean", "{:.2f}"),
                           ("ap_diff_mean", "{:+.4f}"), ("ap_nb_lo", "{:+.4f}"), ("ap_nb_hi", "{:+.4f}"),
                           ("log_loss_diff_mean", "{:+.5f}"), ("ap_folds_better", "{:.0f}")):
                if not pd.isna(r[m]):
                    put(f"{k}-{m}".replace("_", "-"), r[m], fmt)
        for r in pd.read_csv(EXP3 / "spec_age_bands.csv").itertuples():
            put(f"vthree-{r.strategy}-oe-{r.age_band}".replace("_", "-"), r.oe, "{:.2f}")
        for r in pd.read_csv(EXP3 / "final_v1_paired_nadeau_bengio.csv").itertuples():
            k = f"nb-{r.cohort}-{r.a}-{r.b}-{r.metric}".replace("_", "-")
            for m in ("diff_mean", "nb_lo", "nb_hi"):
                put(f"{k}-{m}".replace("_", "-"), getattr(r, m), "{:+.4f}")
        for r in pd.read_csv(EXP3 / "income_recall_stability.csv").itertuples():
            k = f"inc-{r.income_group}".replace(" ", "-")
            put(f"{k}-cases", f"{r.cases}")
            put(f"{k}-min", r.recall_min_over_reps, "{:.2f}")
            put(f"{k}-max", r.recall_max_over_reps, "{:.2f}")
            put(f"{k}-ever", 100 * r.cases_ever_smoked, "{:.0f}")
            put(f"{k}-age", r.cases_median_age, "{:.0f}")
        for r in pd.read_csv(EXP3 / "training_cohort_odds_ratios.csv").itertuples():
            k = f"or-{r.factor}".replace("_", "-").replace(" ", "-")
            for m in ("crude_or", "crude_lo", "crude_hi", "mh_or", "mh_lo", "mh_hi"):
                if not pd.isna(getattr(r, m)):
                    put(f"{k}-{m}".replace("_", "-"), getattr(r, m), "{:.1f}")
        rj3 = json.loads((EXP3 / "run.json").read_text())
        put("medAgeCases", rj3["descriptive"]["median_age_cases"], "{:.0f}")
        put("medAgeNoncases", rj3["descriptive"]["median_age_noncases"], "{:.0f}")

    cvs = pd.read_csv(RES / "cv" / "summary.csv")
    for r in cvs.itertuples():
        k = f"{r.cohort}-{r.analysis}".replace("_", "-")
        for m in ("ap", "roc_auc", "ap_w", "roc_auc_w", "cal_slope", "cal_intercept", "oe_ratio", "scaled_brier",
                  "brier", "prevalence"):
            for st in ("mean", "sd", "min", "max", "sd_of_rep_means"):
                d = 4 if m in ("ap", "ap_w", "brier", "prevalence", "scaled_brier") else 3
                put(f"{k}-{m}-{st}".replace("_", "-"), getattr(r, f"{m}_{st}"), f"{{:.{d}f}}")
        put(f"{k}-apcv", 100 * r.ap_cv, "{:.0f}")
        put(f"{k}-lift", r.ap_mean / r.prevalence_mean, "{:.1f}")
        put(f"{k}-cases", r.cases_mean, "{:.0f}")
        put(f"{k}-n", r.n_mean, "{:,.0f}")
        R[f"{k}-n"] = R[f"{k}-n"].replace(",", "{,}")
    ops = pd.read_csv(RES / "cv" / "operating_summary.csv")
    for r in ops.itertuples():
        k = f"{r.cohort}-{r.analysis}-{r.operating_point}".replace("_", "-").replace(".", "")
        for m in ("flagged_pct", "precision", "recall", "specificity", "f1"):
            put(f"{k}-{m}".replace("_", "-"), getattr(r, f"{m}_mean"), "{:.1f}" if m == "flagged_pct" else "{:.3f}")
            put(f"{k}-{m}-sd".replace("_", "-"), getattr(r, f"{m}_sd"), "{:.1f}" if m == "flagged_pct" else "{:.3f}")
        put(f"{k}-thrmin", r.threshold_min, "{:.4f}")
        put(f"{k}-thrmax", r.threshold_max, "{:.4f}")
        put(f"{k}-recallmin", r.recall_min)
        put(f"{k}-recallmax", r.recall_max)
    pr = pd.read_csv(RES / "cv" / "paired.csv")
    for r in pr.itertuples():
        k = f"pair-{r.cohort}-{r.a}-{r.b}-{r.metric}".replace("_", "-")
        put(f"{k}-mean", r.mean_diff, "{:.4f}")
        put(f"{k}-sd", r.sd_diff, "{:.4f}")
        put(f"{k}-wins", f"{r.folds_a_higher}")
    cfg = json.loads((RES / "cv" / "run_config.json").read_text())
    put("cvWall", cfg["wall_s"] / 60, "{:.0f}")
    put("cvTasks", f"{cfg['tasks']}")

    fm = pd.read_csv(RES / "final" / "final_models.csv")
    for r in fm.itertuples():
        put(f"final-{r.model}-C".replace("_", "-"), "--" if pd.isna(r.C) else f"{r.C:g}")
        put(f"final-{r.model}-version".replace("_", "-"), tex(r.model_version))
        put(f"final-{r.model}-sha".replace("_", "-"), r.artifact_sha256[:12])
    th = pd.read_csv(RES / "final" / "threshold_transfer.csv")
    for r in th.itertuples():
        k = f"tr-{r.model}-{r.operating_point}".replace("_", "-").replace(".", "")
        put(f"{k}-thr", r.threshold, "{:.4f}")
        for m in ("oof_flagged_pct", "refit_insample_flagged_pct"):
            put(f"{k}-{m}".replace("_", "-"), getattr(r, m), "{:.1f}")
        for m in ("oof_recall", "refit_insample_recall", "oof_precision", "refit_insample_precision"):
            put(f"{k}-{m}".replace("_", "-"), getattr(r, m))
    tj = json.loads((RES / "final" / "train_run.json").read_text())
    put("proxyWorkload", 100 * tj["proxy_workload_train"], "{:.1f}")
    for k, v in tj["versions"].items():
        put(f"ver-{k}".replace("_", "-"), tex(v))

    if (RES / "test" / "test_metrics.csv").exists():
        tm = pd.read_csv(RES / "test" / "test_metrics.csv")
        for r in tm.itertuples():
            k = f"test-{r.model}-{r.subset}".replace("_", "-")
            put(f"{k}-n", f"{r.n:,}".replace(",", "{,}"))
            put(f"{k}-cases", f"{r.cases}")
            for m in ("ap", "roc_auc", "oe_ratio", "scaled_brier"):
                d = 4 if m in ("ap", "scaled_brier") else 3
                for suf in ("", "_row_lo", "_row_hi", "_psu_lo", "_psu_hi"):
                    put(f"{k}-{m}{suf}".replace("_", "-"), getattr(r, f"{m}{suf}"), f"{{:.{d}f}}")
            for m in ("cal_slope", "cal_intercept", "prevalence", "ap_w", "roc_auc_w", "brier"):
                put(f"{k}-{m}".replace("_", "-"), getattr(r, m), "{:.4f}" if m in ("prevalence", "ap_w", "brier")
                    else "{:.3f}")
            put(f"{k}-lift", r.ap / r.prevalence, "{:.1f}")
            put(f"{k}-prevw-pct", 100 * r.prevalence_w, "{:.2f}")
        to = pd.read_csv(RES / "test" / "test_operating_points.csv")
        for r in to.itertuples():
            k = f"testop-{r.model}-{r.subset}-{r.operating_point}".replace("_", "-").replace(".", "")
            for m in ("tp", "fp", "fn", "tn", "n_flagged"):
                put(f"{k}-{m}".replace("_", "-"), f"{int(getattr(r, m)):,}".replace(",", "{,}"))
            for m in ("precision", "recall", "specificity", "f1", "precision_w", "recall_w"):
                put(f"{k}-{m}".replace("_", "-"), getattr(r, m))
            put(f"{k}-flagged-pct", r.flagged_pct, "{:.1f}")
            if r.tp:
                put(f"{k}-fp-per-tp", r.fp / r.tp, "{:.0f}")
            for m in ("recall", "precision"):
                for suf in ("_row_lo", "_row_hi", "_psu_lo", "_psu_hi"):
                    if hasattr(r, f"{m}{suf}"):
                        put(f"{k}-{m}{suf}".replace("_", "-"), getattr(r, f"{m}{suf}"))
        tr_ = json.loads((RES / "test" / "test_run.json").read_text())
        put("testDate", tr_["evaluated_utc"][:10])
        put("testRecentN", f"{tr_['recent_subset']['rows']:,}".replace(",", "{,}"))
        put("testRecentCases", f"{tr_['recent_subset']['cases']}")

    # post hoc checks (scripts/posthoc_checks.py): nothing fitted or selected
    ph = RES / "posthoc"
    if (ph / "test_slope_ci.json").exists():
        for m, v in json.loads((ph / "test_slope_ci.json").read_text()).items():
            if isinstance(v, dict):
                put(f"test-{m}-slope-lo".replace("_", "-"), v["row_lo"], "{:.2f}")
                put(f"test-{m}-slope-hi".replace("_", "-"), v["row_hi"], "{:.2f}")
    if (ph / "age_band_calibration.csv").exists():
        for r in pd.read_csv(ph / "age_band_calibration.csv").dropna(subset=["oe_ratio"]).itertuples():
            k = f"ageband-{r.age_band}"
            put(f"{k}-oe", r.oe_ratio, "{:.2f}")
            put(f"{k}-cases", f"{r.cases}")
            put(f"{k}-expected", r.expected, "{:.0f}")
            put(f"{k}-auc", r.roc_auc, "{:.2f}")

    # historical
    e1 = pd.read_csv(HIST / "model_comparison.csv")
    e1 = e1[e1["analysis"] == "primary"]
    for r in e1.itertuples():
        k = f"e1-{r.variant}".replace("_", "-").replace(":", "-")
        put(f"{k}-ap", r.ap_fold_mean, "{:.4f}")
        put(f"{k}-apsd", r.ap_fold_sd, "{:.4f}")
        put(f"{k}-roc", r.roc_auc_fold_mean)
        put(f"{k}-appooled", r.ap_pooled, "{:.4f}")
        if not pd.isna(r.ap_boot_lo):
            put(f"{k}-bootlo", r.ap_boot_lo, "{:.4f}")
            put(f"{k}-boothi", r.ap_boot_hi, "{:.4f}")
    e2 = pd.read_csv(HIST / "e2_model_summary.csv")
    for r in e2.itertuples():
        put(f"e2-{r.model}-ap".replace("_", "-"), r.outer_ap_mean, "{:.4f}")
        put(f"e2-{r.model}-apsd".replace("_", "-"), r.outer_ap_sd, "{:.4f}")
        put(f"e2-{r.model}-roc".replace("_", "-"), r.outer_roc_auc_mean)
        if not pd.isna(r.pooled_oof_ap_secondary):
            put(f"e2-{r.model}-pooled", r.pooled_oof_ap_secondary, "{:.4f}")
    e2cfg = json.loads((HIST / "experiment_config.json").read_text())["e2"]
    put("eTwoFits", f"{e2cfg['fits_run']}")
    put("eTwoWall", e2cfg["wall_s"] / 60, "{:.0f}")
    put("eTwoWarn", f"{e2cfg['configs_with_warnings']}")
    cc = pd.read_csv(HIST / "e3_convergence_correction.csv")
    for r in cc.itertuples():
        put(f"e3corr-{r.config}-ap", r.outer_ap, "{:.4f}")

    # tests and docker (saved by the verification commands documented in README.md)
    # final_v1 record (2026-12-03) and the latest full run (handoff audit, results/handoff_audit/)
    for pre, junit in (("tests", RES / "verification" / "pytest.xml"),
                       ("testsNow", ROOT / "results" / "handoff_audit" / "pytest.xml")):
        if junit.exists():
            ts = ET.parse(junit).getroot()
            ts = ts if ts.tag == "testsuite" else ts.find("testsuite")
            tot, fail, err, skip = (int(ts.get(a)) for a in ("tests", "failures", "errors", "skipped"))
            put(f"{pre}Total", f"{tot}")
            put(f"{pre}Passed", f"{tot - fail - err - skip}")
            put(f"{pre}Failed", f"{fail + err}")
            put(f"{pre}Skipped", f"{skip}")
            put(f"{pre}Date", (ts.get("timestamp") or "")[:10])
    ds = RES / "verification" / "docker_smoke.json"
    if ds.exists():
        d = json.loads(ds.read_text())
        put("docker-checks-passed", str(d["checks_passed"]))
        put("docker-checks", str(d["checks"]))
        put("docker-model-version", tex(d["model_version"]))
        put("docker-max-abs-probability-difference", f"{d['max_abs_probability_difference']:.1e}")
        put("docker-image-size-mb", str(d["image_size_mb"]))
        put("docker-checked", d["checked_utc"][:10])
    for pre, f in (("dockerNow", "docker_smoke.json"), ("composeNow", "docker_compose_smoke.json")):
        ds = ROOT / "results" / "handoff_audit" / f  # re-run of the same 11 checks on the current image
        if ds.exists():
            d = json.loads(ds.read_text())
            put(f"{pre}-passed", str(d["checks_passed"]))
            put(f"{pre}-checks", str(d["checks"]))
            put(f"{pre}-checked", d["checked_utc"][:10])


def write_numbers():
    lines = [r"% generated by build.py from the saved pipeline outputs - do not edit"]
    for k, v in sorted(R.items()):
        lines.append(rf"\expandafter\def\csname r@{k}\endcsname{{{v}}}")
    (GEN / "numbers.tex").write_text("\n".join(lines) + "\n", encoding="utf-8")


def tables():
    cvs = pd.read_csv(RES / "cv" / "summary.csv")
    order = ["logreg_age_only", "logreg_age_smoking", "logreg_reduced", "xgb_reduced", "logreg_full", "xgb_full"]
    a = cvs[cvs["cohort"] == "all"].set_index("analysis").loc[order]
    write_table("cv_discrimination", [[NAMES[i], f"{f(r.ap_mean, 4)} $\\pm$ {f(r.ap_sd, 4)}",
                                       f"{f(r.ap_min, 4)}--{f(r.ap_max, 4)}", f"{r.ap_mean / r.prevalence_mean:.1f}",
                                       f"{f(r.roc_auc_mean)} $\\pm$ {f(r.roc_auc_sd)}", f(r.ap_w_mean, 4),
                                       f(r.roc_auc_w_mean)] for i, r in a.iterrows()])
    write_table("cv_calibration", [[NAMES[i], f"{f(r.oe_ratio_mean)} $\\pm$ {f(r.oe_ratio_sd)}",
                                    f"{f(r.cal_intercept_mean)} $\\pm$ {f(r.cal_intercept_sd)}",
                                    f"{f(r.cal_slope_mean)} $\\pm$ {f(r.cal_slope_sd)}",
                                    f"{r.brier_mean:.5f}", f"{f(r.scaled_brier_mean, 4)} $\\pm$ {f(r.scaled_brier_sd, 4)}"]
                                   for i, r in a.iterrows()])
    rc = cvs[cvs["cohort"] == "recent"].set_index("analysis").loc[["logreg_age_smoking", "logreg_reduced",
                                                                    "logreg_full"]]
    rows = []
    for i, r in rc.iterrows():
        al = a.loc[i]
        rows.append([NAMES[i], f"{f(al.roc_auc_mean)} $\\pm$ {f(al.roc_auc_sd)}",
                     f"{f(r.roc_auc_mean)} $\\pm$ {f(r.roc_auc_sd)}", f"{f(al.ap_mean, 4)} ({al.ap_mean / al.prevalence_mean:.1f}$\\times$)",
                     f"{f(r.ap_mean, 4)} ({r.ap_mean / r.prevalence_mean:.1f}$\\times$)", f(r.cal_slope_mean)])
    write_table("recent", rows)

    ops = pd.read_csv(RES / "cv" / "operating_summary.csv")
    ops = ops[ops["cohort"] == "all"]
    rows = []
    for an, op in [("logreg_reduced", "recall_0.60"), ("logreg_reduced", "max_f1"),
                   ("logreg_reduced", "matched_workload"), ("logreg_reduced", "fixed_0.5"),
                   ("xgb_reduced", "recall_0.60"), ("logreg_full", "recall_0.60"), ("logreg_full", "max_f1"),
                   ("logreg_age_smoking", "recall_0.60"), ("uspstf_proxy", "rule")]:
        r = ops[(ops["analysis"] == an) & (ops["operating_point"] == op)].iloc[0]
        thr = "--" if pd.isna(r.threshold_min) else f"{r.threshold_min:.4f}--{r.threshold_max:.4f}"
        rows.append([NAMES[an], OPS[op], thr, f"{r.flagged_pct_mean:.1f}", f(r.precision_mean),
                     f"{f(r.recall_mean)} $\\pm$ {f(r.recall_sd)}", f(r.specificity_mean), f(r.f1_mean),
                     f(r.precision_w_mean), f(r.recall_w_mean)])
    write_table("cv_operating", rows)

    pr = pd.read_csv(RES / "cv" / "paired.csv")
    rows = []
    for r in pr.itertuples():
        if r.metric == "cal_slope":
            continue
        rows.append([r.cohort, f"{NAMES[r.a]} $-$ {NAMES[r.b]}", {"ap": "AP", "roc_auc": "ROC-AUC"}[r.metric],
                     f"{r.mean_diff:+.4f}", f"{r.sd_diff:.4f}", f"{r.min_diff:+.4f} to {r.max_diff:+.4f}",
                     f"{r.folds_a_higher}/{r.folds}"])
    write_table("paired", rows)

    th = pd.read_csv(RES / "final" / "threshold_transfer.csv")
    th = th[th["operating_point"] != "fixed_0.5"]
    write_table("transfer", [[NAMES.get(r.model, tex(r.model)), OPS[r.operating_point], f"{r.threshold:.4f}",
                              f"{r.oof_flagged_pct:.1f}", f"{r.refit_insample_flagged_pct:.1f}", f(r.oof_recall),
                              f(r.refit_insample_recall)] for r in th.itertuples()])
    fm = pd.read_csv(RES / "final" / "final_models.csv")
    write_table("final_models", [[NAMES.get(r.model, tex(r.model)), r.role, r.feature_set,
                                  "--" if pd.isna(r.C) else f"{r.C:g}", r"\texttt{" + r.artifact_sha256[:12] + "}"]
                                 for r in fm.itertuples()])
    co = pd.read_csv(RES / "final" / "coefficients_lr_reduced.csv").sort_values("coef_per_sd", ascending=False)
    ab = RES / "posthoc" / "age_band_calibration.csv"
    if ab.exists():
        ab = pd.read_csv(ab).dropna(subset=["oe_ratio"])
        write_table("age_bands", [[r.age_band.replace("-", "--"), f"{r.n:,}", r.cases, f"{r.expected:.1f}",
                                   f"{r.oe_ratio:.2f}", f"{r.oe_lo:.2f}--{r.oe_hi:.2f}", f"{r.roc_auc:.2f}"]
                                  for r in ab.itertuples()])
    write_table("coefficients", [[tex(r.column), f"{r.coef_per_sd:+.3f}", f"{r.odds_ratio_per_sd:.2f}"]
                                 for r in co.itertuples()])

    # historical
    e1 = pd.read_csv(HIST / "model_comparison.csv")
    e1 = e1[e1["analysis"] == "primary"].sort_values("ap_fold_mean", ascending=False)
    write_table("e1", [[tex(r.variant), f"{r.ap_fold_mean:.4f}", f(r.ap_fold_sd, 4), f"{r.ap_pooled:.4f}",
                        "--" if pd.isna(r.ap_boot_lo) else f"{r.ap_boot_lo:.4f}--{r.ap_boot_hi:.4f}",
                        f(r.roc_auc_fold_mean)] for r in e1.itertuples()])
    e2 = pd.read_csv(HIST / "e2_model_summary.csv")
    write_table("e2", [[NAMES[r.model], f"{r.outer_ap_mean:.4f}", f(r.outer_ap_sd, 4),
                        f"{r.outer_ap_min:.4f}--{r.outer_ap_max:.4f}", f(r.outer_roc_auc_mean),
                        f(r.pooled_oof_ap_secondary, 4), "--" if pd.isna(r.e1_default_ap_mean) else f(r.e1_default_ap_mean, 4)]
                       for r in e2.itertuples()])
    e3 = pd.read_csv(HIST / "e3_summary.csv")
    e3 = e3[e3["set"] == "primary"]
    write_table("e3", [[NAMES[r.model], OPS[r.operating_point],
                        "--" if pd.isna(r.threshold_min) else f"{r.threshold_min:.4f}--{r.threshold_max:.4f}",
                        f"{r.flagged_pct_mean:.1f}", f(r.precision_mean), f(r.recall_mean), f(r.specificity_mean),
                        f"{r.tp_sum}/{r.fp_sum}/{r.fn_sum}"] for r in e3.itertuples()])

    if (RES / "test" / "test_metrics.csv").exists():
        tm = pd.read_csv(RES / "test" / "test_metrics.csv")
        sci = RES / "posthoc" / "test_slope_ci.json"
        sci = json.loads(sci.read_text()) if sci.exists() else {}

        def slope_cell(r):
            v = sci.get(r.model) if r.subset == "all" else None
            return f(r.cal_slope) + (f" ({v['row_lo']:.2f}--{v['row_hi']:.2f})" if v else "")
        write_table("test_metrics", [[NAMES.get(r.model, tex(r.model)) + (" (recent)" if r.subset != "all" else ""),
                                      f"{r.n:,}/{r.cases}", f"{r.ap:.4f}", f"{r.ap_row_lo:.4f}--{r.ap_row_hi:.4f}",
                                      f"{r.ap_psu_lo:.4f}--{r.ap_psu_hi:.4f}", f(r.roc_auc),
                                      f"{r.roc_auc_row_lo:.3f}--{r.roc_auc_row_hi:.3f}"] for r in tm.itertuples()])
        write_table("test_calibration", [[NAMES.get(r.model, tex(r.model)) + (" (recent)" if r.subset != "all" else ""),
                                          f(r.oe_ratio), f"{r.oe_ratio_row_lo:.2f}--{r.oe_ratio_row_hi:.2f}",
                                          f(r.cal_intercept), slope_cell(r), f"{r.brier:.5f}",
                                          f(r.scaled_brier, 4), f(r.ap_w, 4), f(r.roc_auc_w)] for r in tm.itertuples()])
        to = pd.read_csv(RES / "test" / "test_operating_points.csv")
        rows = []
        for r in to.itertuples():
            if r.operating_point == "fixed_0.5" and r.model != "lr_reduced":
                continue
            ci = "--" if pd.isna(getattr(r, "recall_row_lo", float("nan"))) else \
                f"{r.recall_row_lo:.2f}--{r.recall_row_hi:.2f}"
            name = "Comparator rule" if r.model == "uspstf_proxy" else NAMES.get(r.model, tex(r.model))
            rows.append([name + (" (recent)" if r.subset != "all" else ""),
                         OPS[r.operating_point], "--" if pd.isna(r.threshold) else f"{r.threshold:.4f}",
                         f"{int(r.n_flagged):,} ({r.flagged_pct:.1f})", f"{int(r.tp)}/{int(r.fp):,}/{int(r.fn)}",
                         f(r.precision), f(r.recall) + ("" if ci == "--" else f" ({ci})"), f(r.specificity)])
        write_table("test_operating", rows)

    # final-report audit follow-up (training rows only)
    if (EXP3 / "spec_summary.csv").exists():
        sp = pd.read_csv(EXP3 / "spec_summary.csv").set_index("strategy")
        bd = pd.read_csv(EXP3 / "spec_age_bands.csv").set_index(["strategy", "age_band"])["oe"]
        lab = {"linear": r"\textbf{final\_v1 specification}", "age_x_smoking": r"+ age $\times$ ever-smoking (1)",
               "year": "+ survey year (5)", "region": "+ Census region (4)", "region_year": "+ region + year (9)",
               "region_x_year": r"+ region $\times$ year cells (20)", "regional3": "+ 3 regional variables (3)"}
        rows = []
        for s_, r in sp.iterrows():
            base = s_ == "linear"
            rows.append([lab[s_], f"{r.ap_mean:.4f}",
                         "--" if base else f"{r.ap_diff_mean:+.4f} ({r.ap_nb_lo:+.4f} to {r.ap_nb_hi:+.4f})",
                         "--" if base else f"{int(r.ap_folds_better)}/25",
                         "--" if base else f"{r.log_loss_diff_mean:+.5f}", f"{r.cal_slope_mean:.2f}",
                         f"{bd[(s_, '18-49')]:.2f}", f"{bd[(s_, '65-74')]:.2f}"])
        write_table("v3_spec", rows)
        nb = pd.read_csv(EXP3 / "final_v1_paired_nadeau_bengio.csv")
        short = {"logreg_full": "LR full", "logreg_reduced": "LR reduced", "xgb_reduced": "XGB reduced",
                 "logreg_age_smoking": "LR age + smoking", "logreg_age_only": "LR age only", "xgb_full": "XGB full"}
        rows = []
        for (co, a, b), g in nb.groupby(["cohort", "a", "b"], sort=False):
            g = g.set_index("metric")
            cell = lambda m: f"{g.loc[m, 'diff_mean']:+.4f} ({g.loc[m, 'nb_lo']:+.4f} to {g.loc[m, 'nb_hi']:+.4f})"  # noqa: E731
            rows.append([f"{short[a]} $-$ {short[b]}" + (" (recent)" if co == "recent" else ""), cell("ap"),
                         f"{int(g.loc['ap', 'folds_a_higher'])}/25", cell("roc_auc")])
        write_table("nb_final", rows)
        orr = pd.read_csv(EXP3 / "training_cohort_odds_ratios.csv")
        nm = {"ever smoked": "Ever smoked", "copd": "COPD", "heart_disease": "Heart disease",
              "hypertension": "Hypertension", "diabetes": "Diabetes", "asthma": "Asthma",
              "ever e-cigarette": "Ever used e-cigarettes"}
        write_table("or_train", [[nm[r.factor], f"{r.cases_exposed}/{r.cases_unexposed}",
                                  f"{r.crude_or:.1f} ({r.crude_lo:.1f}--{r.crude_hi:.1f})",
                                  "--" if pd.isna(r.mh_or) else f"{r.mh_or:.1f} ({r.mh_lo:.1f}--{r.mh_hi:.1f})",
                                  "--" if pd.isna(r.mh_or) else r.adjusted_for] for r in orr.itertuples()])

    # rare-event study (training rows only)
    if (RARE / "strategy_summary.csv").exists():
        rs = pd.read_csv(RARE / "strategy_summary.csv").set_index("strategy")
        pp = pd.read_csv(RARE / "paired_nadeau_bengio.csv").set_index("strategy")
        rows = []
        for s_ in RARE_ORDER:
            r = rs.loc[s_]
            dec = s_ != "majority"  # a constant score has no meaningful threshold
            rows.append([RARE_NAMES[s_], f"{r.ap_mean:.4f} $\\pm$ {r.ap_sd:.4f}", f(r.roc_auc_mean),
                         f"{r.log_loss_mean:.4f}", f(r.cal_slope_mean, 2), f(r.oe_ratio_mean, 3),
                         f(r['recall_0.60_recall_mean'], 2) if dec else "--",
                         f(r['recall_0.60_precision_mean'], 3) if dec else "--",
                         f(r['recall_0.60_flagged_pct_mean'], 1) if dec else "--"])
        write_table("rare_strategies", rows)
        rows = []
        for s_ in [x for x in RARE_ORDER if x in pp.index]:
            r = pp.loc[s_]
            rows.append([RARE_NAMES[s_], f"{r.ap_diff_mean:+.4f}", f"{r.ap_nb_lo:+.4f} to {r.ap_nb_hi:+.4f}",
                         f"{int(r.ap_folds_better)}/25", f"{int(r.ap_reps_better)}/5", f"{r.log_loss_diff_mean:+.4f}",
                         f"{r.log_loss_nb_lo:+.4f} to {r.log_loss_nb_hi:+.4f}"])
        write_table("rare_paired", rows)
        sw = pd.read_csv(RARE / "threshold_sweep_final_v1.csv")
        sw = sw[sw["threshold"].isin([0.002, 0.005, 0.0125, 0.05, 0.5]) | sw["frozen_operating_point"].notna()]
        write_table("rare_sweep", [[f"{r.threshold:.4f}", OPS.get(r.frozen_operating_point, "") if isinstance(r.frozen_operating_point, str) else "",
                                    f(r.recall, 2), "--" if pd.isna(r.precision) else f(r.precision), f(r.specificity),
                                    f(r.f1), f(r.mcc), f"{r.flagged_pct:.1f}"] for r in sw.itertuples()])
        sg = pd.read_csv(RARE / "subgroups_final_v1.csv")
        sg = sg[sg["variable"].isin(["sex", "race_ethnicity", "income_group", "age_band"]) & (sg["level"] != "Unknown")
                & (sg["level"] != "age unknown")]
        write_table("rare_subgroups", [[tex(r.variable).replace("\\_", " "), tex(r.level).replace("-", "--"), f"{r.n:,}", r.cases,
                                        "--" if r.cases < 20 or pd.isna(r.recall) else f"{r.recall:.2f} ({r.recall_lo:.2f}--{r.recall_hi:.2f})",
                                        "--" if r.cases < 20 or pd.isna(r.precision) else f(r.precision),
                                        f"{r.flagged_pct:.1f}", f(r.oe_ratio, 2),
                                        "no conclusion" if r.cases < 20 else ("low" if r.cases < 50 else "adequate")]
                                       for r in sg.itertuples()])


def registry():
    """\\R{reg-...} macros and the master-experiment, income and age-band tables, all read from the results registry
    (scripts/build_results_registry.py). Values the build also reads directly are cross-checked, so the report and the
    registry cannot disagree silently."""
    reg = json.loads(REGISTRY.read_text())
    val = {k: v["value"] for k, v in reg["values"].items()}
    for rk, key, fmt in [("cohort.train.rows", "nTrain", "{:,}"), ("cohort.train.cases", "cTrain", "{}"),
                         ("cohort.test.rows", "nTest", "{:,}"), ("cohort.test.cases", "cTest", "{}"),
                         ("final_v1.threshold", "thrPrimary", "{:.5f}"), ("test.lr_reduced.ap", "test-lr-reduced-all-ap", "{:.4f}"),
                         ("test.lr_reduced.roc_auc", "test-lr-reduced-all-roc-auc", "{:.3f}"),
                         ("cv.logreg_reduced.ap_mean", "all-logreg-reduced-ap-mean", "{:.4f}"), ("e1.features", "nEOne", "{}")]:
        got, want = R[key], minus(fmt.format(val[rk]).replace(",", "{,}"))
        assert got == want, f"registry {rk} ({want}) disagrees with build value {key} ({got})"
    fmts = {"oe": "{:.2f}", "oe_lo": "{:.2f}", "oe_hi": "{:.2f}", "oe_min_over_reps": "{:.2f}", "oe_max_over_reps": "{:.2f}",
            "recall": "{:.2f}", "recall_lo": "{:.2f}", "recall_hi": "{:.2f}", "precision": "{:.3f}", "specificity": "{:.3f}",
            "flagged_pct": "{:.1f}", "roc_auc": "{:.2f}", "recall_min_over_reps": "{:.2f}", "recall_max_over_reps": "{:.2f}",
            "difference": "{:+.2f}", "diff_lo": "{:+.2f}", "diff_hi": "{:+.2f}", "recall_others": "{:.2f}",
            "median_p_cases": "{:.4f}", "ever_smoked_cases": "{:.2f}", "expected": "{:.0f}", "cases_per_fold": "{:.0f}",
            "ap_diff_mean": "{:+.4f}", "ap_nb_lo": "{:+.4f}", "ap_nb_hi": "{:+.4f}", "log_loss_diff_mean": "{:+.5f}",
            "log_loss_nb_lo": "{:+.5f}", "log_loss_nb_hi": "{:+.5f}", "cal_slope_mean": "{:.2f}", "ap_drop_mean": "{:.4f}",
            "ap_min": "{:.3f}", "ap_max": "{:.3f}", "roc_min": "{:.2f}", "roc_max": "{:.2f}"}
    for k, x in val.items():
        if not (k.startswith(("ageband.", "income.", "race.", "never_smokers.", "perm.", "v4.", "uncert.")) or k.startswith("e1.")):
            continue
        last = k.split(".")[-1]
        if k == "uncert.high_same_flag_all_reps":
            out = f"{100 * x:.0f}"
        elif k.startswith("uncert.") and isinstance(x, float):
            out = ("{:+.2f}" if "income_diff" in k and "ratio" not in k else "{:.2f}").format(x)
        elif isinstance(x, str):
            out = tex(x)
        elif last in fmts:
            out = fmts[last].format(x)
        elif last.startswith(("oe_", "recall_")):
            out = f"{x:.2f}"
        else:
            out = f"{x:,.0f}".replace(",", "{,}")
        put("reg-" + k.replace(".", "-").replace("_", "-"), minus(out))

    # master experiment table (appendix)
    def cell(x):  # digit-digit hyphen -> en dash (ranges); "x" between words -> times
        return re.sub(r"(?<=\d)-(?=\d)", "--", tex(x)).replace(" x ", r" $\times$ ")
    write_table("master", [[tex(e["id"]).replace(r"\_", r"\_\allowbreak{}"), cell(e["objective"]), cell(e["feature_set"]),
                            cell(e["ap"]), cell(e["calibration"]), cell(e["decision"])] for e in reg["experiments"]])
    # income decisions (training OOF, repetition 0) with stability
    sg = pd.read_csv(EXP4 / "subgroup_decisions.csv").set_index(["variable", "level"])
    fr = pd.read_csv(EXP4 / "income_fold_recall.csv").set_index("income_group")
    rows = []
    for lvl in ["Below poverty", "Low", "Middle", "High"]:
        r, q = sg.loc[("income_group", lvl)], fr.loc[lvl]
        rows.append([lvl, f"{r.n:,.0f}", f"{r.cases:.0f}", f"{100 * r.cases / r.n:.2f}", f"{r.tp:.0f}/{r.fn:.0f}",
                     f"{r.recall:.2f} ({r.recall_lo:.2f}--{r.recall_hi:.2f})", f"{r.precision:.3f}", f"{r.specificity:.3f}",
                     f"{r.flagged_pct:.1f}", f"{r.roc_auc:.2f}", f"{r.recall_min_over_reps:.2f}--{r.recall_max_over_reps:.2f}",
                     f"{q.recall_q1:.2f}--{q.recall_q3:.2f}"])
    write_table("income", rows)
    # age-band boundary sensitivity (appendix)
    bs = pd.read_csv(EXP4 / "age_band_boundary_sensitivity.csv")
    write_table("ageband_schemes", [[tex(r.scheme.split(" (")[0]) if r.age_band == bs[bs.scheme == r.scheme].age_band.iloc[0] else "",
                                     r.age_band.replace("-", "--"), f"{r.n:,}", f"{r.cases}", f"{r.expected:.1f}",
                                     f"{r.oe:.2f} ({r.oe_lo:.2f}--{r.oe_hi:.2f})", f"{r.oe_min_over_reps:.2f}--{r.oe_max_over_reps:.2f}"]
                                    for r in bs.itertuples()])


FIGURES = {
    "final": ["desc_target_and_timing", "desc_missingness", "cv_discrimination_by_fold", "cv_reduced_vs_full",
              "cv_pr_roc", "cv_calibration", "cv_confusion", "cv_threshold_transfer", "cv_recent_vs_all",
              "test_pr_roc", "test_calibration", "test_confusion"],
    "hist": ["e1_ap_by_fold", "e1_pr_curves", "e2_outer_ap", "e3_logreg_recall60_confusion_matrix",
             "e3_brf_fixed05_confusion_matrix"],
    "eda": ["fig06_smoking_vs_lung_cancer", "fig07_age_vs_lung_cancer", "fig09_odds_ratios_conditions",
            "fig13_regional_factors"],
    "rare": ["strategies_ap_calibration", "threshold_sweep", "permutation_importance", "calibration_strategies"],
    "exp4": ["calibration_by_age_band"],
}


def figures():
    FIGDIR.mkdir(exist_ok=True)
    src = {"final": RES / "figures", "hist": HIST / "figures", "eda": ROOT / "results" / "figures",
           "rare": RARE / "figures", "exp4": EXP4 / "figures"}
    for group, names in FIGURES.items():
        for n in names:
            p = src[group] / f"{n}.png"
            if p.exists():
                shutil.copy2(p, FIGDIR / p.name)
            else:
                print(f"WARNING: figure missing: {p}")


def compile_pdf():
    def run(*cmd):
        r = subprocess.run(cmd, cwd=HERE, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if r.returncode:
            print(r.stdout[-4000:])
            sys.exit(f"{cmd[0]} failed")
    pdf = ["pdflatex", "-interaction=nonstopmode", "-halt-on-error", "main.tex"]
    run(*pdf)
    run("bibtex", "main")
    run(*pdf)
    run(*pdf)
    log = (HERE / "main.log").read_text(encoding="utf-8", errors="replace")
    problems = re.findall(r"(LaTeX Warning: (?:Reference|Citation)[^\n]*|LaTeX Warning: There were undefined[^\n]*)", log)
    overfull = re.findall(r"Overfull \\hbox \((\d+\.\d+)pt too wide\)[^\n]*lines? (\d+)", log)
    big = [o for o in overfull if float(o[0]) > 2]
    missing = re.findall(r"MISSING-R\{([^}]*)\}", (HERE / "main.log").read_text(errors="replace"))
    pages = re.search(r"Output written on main.pdf \((\d+) pages", log)
    print(f"pages: {pages.group(1) if pages else '?'}; undefined refs/cites: {len(problems)}; "
          f"overfull > 2pt: {len(big)}; missing number keys: {sorted(set(missing))}")
    for p in problems[:20]:
        print("  ", p)
    for o in big[:20]:
        print("   overfull", o)
    return not problems and not missing


if __name__ == "__main__":
    GEN.mkdir(exist_ok=True)
    numbers()
    tables()
    registry()
    write_numbers()
    figures()
    ok = compile_pdf()
    # main.pdf is the draft; the published PDF is replaced only on request, after inspection
    if ok and "--publish" in sys.argv:
        shutil.copy2(HERE / "main.pdf", HERE / "project_research_report.pdf")
    sys.exit(0 if ok else 1)
