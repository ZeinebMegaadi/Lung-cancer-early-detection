"""Single machine-readable registry of the project's verified results -> results/registry/.

    python scripts/build_results_registry.py          (seconds; reads saved outputs only, fits nothing)
    python scripts/build_results_registry.py --accept-changed-sources   (after a source change has been explained)

Every value is READ from a saved output file (never typed in) and carries its source path, the SHA-256 of that file at
build time and the selector used. The registry is derived evidence: it reads results/ and models/ and writes ONLY
results/registry/verified_results.json and results/registry/experiment_master_table.{csv,md}. It never edits,
re-computes or replaces a historical output. A missing source or a selector matching no row stops the build. If a
source already in the registry has a different SHA-256 now, the build stops too, unless --accept-changed-sources is
given: a changed historical output must be explained, not silently re-hashed. tests/test_results_registry.py fails
while the stored hashes and the files disagree.

Consumers: docs/report/build.py (\\R{reg-...} macros and the master experiment table), api/main.py (/api/results and
the post-freeze limitations shown on the website), tests/test_results_registry.py (consistency checks).
"""

import hashlib
import json
import sys
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results" / "registry"
SOURCES: dict[str, str] = {}
VALUES: dict[str, dict] = {}


def sha256(rel):
    return hashlib.sha256((ROOT / rel).read_bytes()).hexdigest()


def same_content(rel, recorded):
    """True if the file still hashes to `recorded`, whatever its line endings. Git stores text with LF
    (.gitattributes), a Windows checkout may hold CRLF, and the stored hashes came from such a checkout."""
    b = (ROOT / rel).read_bytes()
    lf = b.replace(b"\r\n", b"\n")
    return recorded in {hashlib.sha256(x).hexdigest() for x in (b, lf, lf.replace(b"\n", b"\r\n"))}


def src(rel):
    SOURCES.setdefault(rel, sha256(rel))
    return rel


def csv(rel):
    return pd.read_csv(ROOT / src(rel))


def jsn(rel):
    return json.loads((ROOT / src(rel)).read_text())


def put(key, value, rel, selector, description):
    assert key not in VALUES, f"duplicate registry key {key}"
    if hasattr(value, "item"):
        value = value.item()
    if isinstance(value, float) and value != value:
        value = None  # NaN (e.g. precision when nothing is flagged) -> JSON null
    VALUES[key] = {"value": value, "source": rel, "selector": selector, "description": description}
    return value


def one(df, **where):
    m = pd.Series(True, index=df.index)
    for k, v in where.items():
        m &= df[k] == v
    assert m.sum() == 1, f"selector {where} matched {int(m.sum())} rows"
    return df[m].iloc[0]


def build():
    # ------------------------------------------------------------------ cohort, model version, threshold
    f = "data/processed/cohort_summary.json"
    cs = jsn(f)
    put("cohort.rows", cs["rows"], f, "rows", "adults in the corrected modelling cohort (NHIS 2019-2023)")
    put("cohort.cases", cs["cases"], f, "cases", "adults reporting a lung-cancer history (CANEV_A and LUNGCAN_A)")
    put("cohort.prevalence", cs["cases"] / cs["rows"], f, "cases / rows", "outcome prevalence")
    for s in ("train", "test"):
        put(f"cohort.{s}.rows", cs["by_split"][s]["rows"], f, f"by_split.{s}.rows", f"{s} rows")
        put(f"cohort.{s}.cases", cs["by_split"][s]["cases"], f, f"by_split.{s}.cases", f"{s} cases")
    put("cohort.sha256", cs["sha256"], f, "sha256", "SHA-256 of data/processed/cohort.csv.gz")

    f = "models/final_v1/lr_reduced.json"
    man = jsn(f)
    put("final_v1.model_version", man["model_version"], f, "model_version", "approved model version")
    put("final_v1.artifact_sha256", man["artifact_sha256"], f, "artifact_sha256", "SHA-256 of the frozen artifact")
    put("final_v1.threshold", man["thresholds"]["recall_0.60"], f, "thresholds.recall_0.60",
        "frozen primary threshold (highest with training out-of-fold recall >= 0.60)")  # fmt: skip
    put("final_v1.training_rows", man["training_data"]["rows"], f, "training_data.rows", "rows used for the final fit")
    put("final_v1.input_fields", len(man["input_schema"]["fields"]), f, "len(input_schema.fields)", "input fields")
    put("final_v1.matrix_columns", len(man["feature_set"]["matrix_columns"]), f, "len(feature_set.matrix_columns)",
        "model-matrix columns of the approved model")  # fmt: skip

    # ------------------------------------------------------------------ final_v1 cross-validation (training rows)
    f = "results/final_v1/cv/summary.csv"
    s = csv(f)
    put("cv.analyses", int((s["cohort"] == "all").sum()), f, "rows with cohort=all", "final_v1 CV analyses")
    for a in ["logreg_reduced", "logreg_full", "xgb_reduced", "xgb_full", "logreg_age_only", "logreg_age_smoking"]:
        r = one(s, cohort="all", analysis=a)
        for m in [
            "ap_mean",
            "ap_sd",
            "roc_auc_mean",
            "oe_ratio_mean",
            "cal_slope_mean",
            "cal_intercept_mean",
            "brier_mean",
        ]:
            put(f"cv.{a}.{m}", r[m], f, f"cohort=all, analysis={a}, column={m}", f"final_v1 CV (25 folds), {a}, {m}")
    f = "results/final_v1/cv/operating_summary.csv"
    o = csv(f)
    for op in ["recall_0.60", "fixed_0.5", "max_f1", "matched_workload"]:
        r = one(o, cohort="all", analysis="logreg_reduced", operating_point=op)
        for m in [
            "recall_mean",
            "precision_mean",
            "specificity_mean",
            "flagged_pct_mean",
            "threshold_min",
            "threshold_max",
        ]:
            put(f"cv.ops.{op}.{m}", r[m], f, f"cohort=all, analysis=logreg_reduced, operating_point={op}, column={m}",
                f"final_v1 CV, thresholds chosen on inner folds, {op}, {m}")  # fmt: skip
    f = "results/rare_event_v1/threshold_sweep_final_v1.csv"
    sw = csv(f)
    for op in ["recall_0.60", "fixed_0.5", "max_f1", "matched_workload"]:
        r = one(sw, frozen_operating_point=op)
        for m in ["recall", "precision", "specificity", "flagged_pct", "tp", "fp", "fn", "tn"]:
            put(f"cv.frozen.{op}.{m}", r[m], f, f"frozen_operating_point={op}, column={m}",
                f"training OOF at the frozen {op} threshold, mean of 5 repetitions, {m}")  # fmt: skip

    # ------------------------------------------------------------------ held-out test (single evaluation, 2026-12-03)
    f = "results/final_v1/test/test_metrics.csv"
    t = csv(f)
    for model in ["lr_reduced", "lr_full", "xgb_reduced"]:
        r = one(t, model=model, subset="all")
        for m in ["n", "cases", "ap", "ap_psu_lo", "ap_psu_hi", "roc_auc", "roc_auc_psu_lo", "roc_auc_psu_hi", "oe_ratio",
                  "oe_ratio_psu_lo", "oe_ratio_psu_hi", "cal_slope", "cal_intercept", "brier"]:  # fmt: skip
            put(f"test.{model}.{m}", r[m], f, f"model={model}, subset=all, column={m}", f"held-out test, {model}, {m}")
    f = "results/final_v1/test/test_operating_points.csv"
    t = csv(f)
    r = one(t, model="lr_reduced", subset="all", operating_point="recall_0.60")
    for m in [
        "threshold",
        "tp",
        "fp",
        "fn",
        "tn",
        "recall",
        "recall_psu_lo",
        "recall_psu_hi",
        "precision",
        "specificity",
        "flagged_pct",
    ]:
        put(f"test.ops.recall_0.60.{m}", r[m], f, f"model=lr_reduced, subset=all, operating_point=recall_0.60, column={m}",
            f"held-out test at the frozen threshold, {m}")  # fmt: skip
    f = "results/final_v1/test/test_run.json"
    put("test.evaluated_utc", jsn(f)["evaluated_utc"], f, "evaluated_utc", "date of the single held-out evaluation")

    # ------------------------------------------------------------------ E1-E3 (historical; 37-column set, 5 folds seed 42)
    f = "results/modelling/model_comparison.csv"
    e1 = csv(f)
    e1 = e1[e1["analysis"] == "primary"]
    variants = e1[~e1["model"].isin(["dummy", "uspstf_proxy"])]
    put("e1.variants", len(variants), f, "analysis=primary, model not in {dummy, uspstf_proxy}", "E1 model variants")
    put("e1.rows_total", len(e1), f, "analysis=primary", "E1 rows incl. prior-only baseline and comparator rule")
    put("e1.ap_min", variants["ap_fold_mean"].min(), f, "min ap_fold_mean over model variants", "lowest E1 variant AP")
    put("e1.ap_max", variants["ap_fold_mean"].max(), f, "max ap_fold_mean over model variants", "highest E1 variant AP")
    put("e1.roc_min", variants["roc_auc_fold_mean"].min(), f, "min roc_auc_fold_mean", "lowest E1 variant ROC-AUC")
    put("e1.roc_max", variants["roc_auc_fold_mean"].max(), f, "max roc_auc_fold_mean", "highest E1 variant ROC-AUC")
    put(
        "e1.best_variant",
        variants.loc[variants["ap_fold_mean"].idxmax(), "variant"],
        f,
        "argmax ap_fold_mean",
        "E1 top AP",
    )
    f = "results/modelling/experiment_config.json"
    ec = jsn(f)
    put("e1.features", ec["feature_sets"]["all"]["n"], f, "feature_sets.all.n", "E1-E3 feature columns")
    put("e1.training_rows", ec["config"]["expected_population"]["train"][0], f, "config.expected_population.train[0]",
        "E1-E3 training rows")  # fmt: skip
    put("e2.n_iter", ec["config"]["n_iter"], f, "config.n_iter", "E2 random configurations per model")
    put("e2.inner_splits", ec["config"]["inner_splits"], f, "config.inner_splits", "E2 inner folds")
    f = "results/modelling/e2_model_summary.csv"
    e2 = csv(f)
    for m in ["logreg", "brf", "xgb"]:
        r = one(e2, model=m)
        put(f"e2.{m}.ap", r["outer_ap_mean"], f, f"model={m}, outer_ap_mean", f"E2 tuned {m}, outer-fold mean AP")
        put(f"e2.{m}.roc_auc", r["outer_roc_auc_mean"], f, f"model={m}, outer_roc_auc_mean", f"E2 tuned {m} ROC-AUC")
        put(f"e2.{m}.e1_default_ap", r["e1_default_ap_mean"], f, f"model={m}, e1_default_ap_mean", f"E1 default {m} AP")
    f = "results/modelling/e3_summary.csv"
    e3 = csv(f)
    e3 = e3[e3["set"] == "primary"]
    for m in ["logreg", "brf", "xgb"]:
        for op in ["fixed_0.5", "recall_0.60"]:
            r = one(e3, model=m, operating_point=op)
            for c in ["recall_mean", "precision_mean", "flagged_pct_mean", "folds_flagging_nobody"]:
                put(
                    f"e3.{m}.{op}.{c}",
                    r[c],
                    f,
                    f"set=primary, model={m}, operating_point={op}, column={c}",
                    f"E3 {m} {op} {c}",
                )

    # ------------------------------------------------------------------ rare-event study and follow-ups (training rows)
    f = "results/rare_event_v1/strategy_summary.csv"
    rs = csv(f)
    models = rs[~rs["strategy"].isin(["majority", "uspstf_proxy_rule", "lr_reduced_regional"])]
    put(
        "rare.strategies",
        len(models),
        f,
        "strategies except majority, rule and the regional ablation",
        "imbalance strategies",
    )
    put("rare.ap_min", models["ap_mean"].min(), f, "min ap_mean", "lowest strategy AP")
    put("rare.ap_max", models["ap_mean"].max(), f, "max ap_mean", "highest strategy AP")
    put("rare.best", models.loc[models["ap_mean"].idxmax(), "strategy"], f, "argmax ap_mean", "highest-AP strategy")
    put("rare.roc_min", models["roc_auc_mean"].min(), f, "min roc_auc_mean", "lowest strategy ROC-AUC")
    put("rare.roc_max", models["roc_auc_mean"].max(), f, "max roc_auc_mean", "highest strategy ROC-AUC")
    put("regional.roc_auc", one(rs, strategy="lr_reduced_regional")["roc_auc_mean"], f, "strategy=lr_reduced_regional",
        "regional ablation ROC-AUC")  # fmt: skip
    for st in ["lr_balanced", "lr_ros_1to1", "lr_w5", "lr_balanced_sigmoid", "majority"]:
        r = one(rs, strategy=st)
        for m in ["ap_mean", "log_loss_mean", "oe_ratio_mean"]:
            put(f"rare.{st}.{m}", r[m], f, f"strategy={st}, column={m}", f"rare-event study, {st}, {m}")
    f = "results/rare_event_v1/paired_nadeau_bengio.csv"
    r = one(csv(f), strategy="lr_reduced_regional")
    for m in ["ap_diff_mean", "ap_nb_lo", "ap_nb_hi", "ap_folds_better", "log_loss_diff_mean"]:
        put(
            f"regional.{m}",
            r[m],
            f,
            f"strategy=lr_reduced_regional, column={m}",
            f"regional ablation vs final_v1 spec, {m}",
        )
    f = "results/rare_event_v1/permutation_importance_final_v1.csv"
    pi = csv(f)
    put("perm.rep0.top2", ", ".join(pi.sort_values("ap_drop_mean", ascending=False)["field"].head(2)), f,
        "two largest ap_drop_mean", "top two fields by permutation importance (repetition-0 folds)")  # fmt: skip

    f = "results/experimental_v2/age_spline_summary.csv"
    sp = csv(f)
    lin = sp.iloc[0]
    assert lin["candidate"].startswith("linear")
    put(
        "spline.max_abs_ap_diff",
        (sp["ap_mean"] - lin["ap_mean"]).abs().max(),
        f,
        "max |ap_mean - linear|",
        "spline AP spread",
    )
    put("spline.max_abs_roc_diff", (sp["roc_auc_mean"] - lin["roc_auc_mean"]).abs().max(), f, "max |roc_auc_mean - linear|",
        "spline ROC-AUC spread")  # fmt: skip
    for c in ["rcs3", "rcs4", "rcs5"]:
        r = one(sp, candidate=c)
        put(
            f"spline.{c}.log_loss_diff",
            r["log_loss_diff_vs_linear_mean"],
            f,
            f"candidate={c}",
            f"{c} log-loss minus linear",
        )
    f = "results/experimental_v2/age_spline_age_bands.csv"
    ab = csv(f)
    put("spline.rcs5.oe_18_49", one(ab, candidate="rcs5", age_band="18-49")["oe"], f, "candidate=rcs5, age_band=18-49",
        "O/E at 18-49 with a 5-knot spline")  # fmt: skip

    f = "results/experimental_v3/spec_summary.csv"
    v3 = csv(f)
    put(
        "v3.specifications", int((v3["strategy"] != "linear").sum()), f, "strategies except linear", "v3 specifications"
    )
    put("v3.max_abs_roc_diff", (v3["roc_auc_mean"] - one(v3, strategy="linear")["roc_auc_mean"]).abs().max(), f,
        "max |roc_auc_mean - linear|", "v3 ROC-AUC spread")  # fmt: skip
    r = one(v3, strategy="age_x_smoking")
    for m in ["ap_diff_mean", "ap_nb_lo", "ap_nb_hi", "log_loss_diff_mean"]:
        put(f"v3.age_x_smoking.{m}", r[m], f, f"strategy=age_x_smoking, column={m}", f"age x smoking interaction, {m}")
    f = "results/experimental_v3/spec_age_bands.csv"
    ab = csv(f)
    put("v3.age_x_smoking.oe_18_49", one(ab, strategy="age_x_smoking", age_band="18-49")["oe"], f,
        "strategy=age_x_smoking, age_band=18-49", "O/E at 18-49 with the age x smoking term")  # fmt: skip

    # ------------------------------------------------------------------ experimental_v4 (age bands, income, importance)
    f = "results/experimental_v4/age_band_boundary_sensitivity.csv"
    bs = csv(f)
    rep = bs[bs["scheme"].str.startswith("report")]
    for _, r in rep.iterrows():
        b = r["age_band"].replace("-", "_")
        for m in ["n", "cases", "expected", "oe", "oe_lo", "oe_hi", "oe_min_over_reps", "oe_max_over_reps"]:
            put(f"ageband.{b}.{m}", r[m], f, f"scheme=report, age_band={r['age_band']}, column={m}",
                f"final_v1 training OOF, ages {r['age_band']}, {m} (mean over 5 repetitions)")  # fmt: skip
    excl = bs[bs["interval_excludes_1"]]
    put("ageband.schemes", bs["scheme"].nunique(), f, "distinct schemes", "band schemes tested")
    put("ageband.schemes_with_young_overprediction", int(bs.groupby("scheme").apply(
        lambda g: bool(g.iloc[0]["oe_hi"] < 1), include_groups=False).sum()), f,
        "schemes whose youngest band has an O/E interval below 1", "persistence of the young-age over-prediction")  # fmt: skip
    put(
        "ageband.bands_excluding_1",
        len(excl),
        f,
        "rows with interval_excludes_1",
        "band x scheme cells with O/E interval excluding 1",
    )
    f = "results/experimental_v4/age_band_other_models.csv"
    om = csv(f)
    for m in ["xgb_reduced", "xgb_full", "logreg_full", "logreg_age_only"]:
        put(f"ageband.other.{m}.oe_18_49", one(om, model=m, age_band="18-49")["oe"], f, f"model={m}, age_band=18-49",
            f"O/E at 18-49 for saved CV model {m}")  # fmt: skip
    f = "results/experimental_v4/ageband_candidates_summary.csv"
    ac = csv(f)
    put("v4.candidates", int((ac["strategy"] != "linear").sum()), f, "strategies except linear", "v4 candidates")
    put("v4.max_abs_roc_diff", (ac["roc_auc_mean"] - one(ac, strategy="linear")["roc_auc_mean"]).abs().max(), f,
        "max |roc_auc_mean - linear|", "v4 ROC-AUC spread")  # fmt: skip
    for c in ["band4", "decade"]:
        r = one(ac, strategy=c)
        for m in ["ap_diff_mean", "ap_nb_lo", "ap_nb_hi", "log_loss_diff_mean", "log_loss_nb_lo", "log_loss_nb_hi",
                  "log_loss_folds_better", "cal_slope_mean"]:  # fmt: skip
            put(f"v4.{c}.{m}", r[m], f, f"strategy={c}, column={m}", f"age-band indicator candidate {c}, {m}")
    f = "results/experimental_v4/ageband_candidates_bands.csv"
    cb = csv(f)
    for c in ["band4", "decade"]:
        for sch, band in [("report (18-49/50-64/65-74/75-85)", "18-49"), ("ten-year", "30-39")]:
            put(f"v4.{c}.oe_{band.replace('-', '_')}", one(cb, strategy=c, scheme=sch, age_band=band)["oe"], f,
                f"strategy={c}, scheme={sch}, age_band={band}", f"O/E of candidate {c} at ages {band}")  # fmt: skip

    f = "results/experimental_v4/subgroup_decisions.csv"
    sg = csv(f)
    for lvl in ["High", "Middle", "Low", "Below poverty"]:
        r = one(sg, variable="income_group", level=lvl)
        k = lvl.lower().replace(" ", "_")
        for m in ["n", "cases", "tp", "fn", "recall", "recall_lo", "recall_hi", "precision", "specificity", "flagged_pct",
                  "oe", "roc_auc", "recall_min_over_reps", "recall_max_over_reps"]:  # fmt: skip
            put(
                f"income.{k}.{m}",
                r[m],
                f,
                f"variable=income_group, level={lvl}, column={m}",
                f"income {lvl}, {m} (rep 0)",
            )
    race = sg[sg["variable"] == "race_ethnicity"]
    put("race.groups_under_20_cases", int((race["cases"] < 20).sum()), f, "race_ethnicity rows with cases < 20",
        "race/ethnicity groups too small for inference")  # fmt: skip
    put("race.black.cases", one(sg, variable="race_ethnicity", level="Black")["cases"], f, "level=Black", "Black cases")
    put(
        "race.black.recall",
        one(sg, variable="race_ethnicity", level="Black")["recall"],
        f,
        "level=Black",
        "Black recall",
    )
    f = "results/experimental_v4/income_recall_difference.csv"
    r = one(csv(f), income_group="High")
    for m in ["recall_others", "difference", "diff_lo", "diff_hi"]:
        put(
            f"income.high_vs_others.{m}", r[m], f, f"income_group=High, column={m}", f"High vs other income groups, {m}"
        )
    f = "results/experimental_v4/income_fold_recall.csv"
    r = one(csv(f), income_group="High")
    put("income.high.folds_below_others", r["folds_high_below_others"], f, "income_group=High",
        "folds (of 25) where high-income recall is below the other groups'")  # fmt: skip
    put("income.high.cases_per_fold", r["cases_per_fold_mean"], f, "income_group=High", "high-income cases per fold")
    f = "results/experimental_v4/income_recall_by_stratum.csv"
    st = csv(f)
    for strat, sk in [("ever smoked", "ever"), ("age >= 65", "age65")]:
        for lvl in ["High", "Middle", "Low", "Below poverty"]:
            put(f"income.{lvl.lower().replace(' ', '_')}.recall_{sk}", one(st, stratum=strat, income_group=lvl)["recall"], f,
                f"stratum={strat}, income_group={lvl}", f"recall among {strat} cases, income {lvl}")  # fmt: skip
    nev = st[st["stratum"] == "never smoked"]
    put("never_smokers.cases", int(nev["cases"].sum()), f, "sum of never-smoked strata", "never-smoking training cases")
    put(
        "never_smokers.tp", int(nev["tp"].sum()), f, "sum of never-smoked strata", "never-smoking cases flagged (rep 0)"
    )
    f = "results/experimental_v4/income_case_profile.csv"
    cp = csv(f)
    for lvl in ["High", "Middle"]:
        r = one(cp, income_group=lvl)
        k = lvl.lower()
        put(
            f"income.{k}.median_p_cases",
            r["median_p_cases"],
            f,
            f"income_group={lvl}",
            "median predicted risk of cases",
        )
        put(
            f"income.{k}.ever_smoked_cases",
            r["ever_smoked"],
            f,
            f"income_group={lvl}",
            "share of cases who ever smoked",
        )
    f = "results/experimental_v4/permutation_importance_stability.csv"
    ps = csv(f)
    for fld in ["age", "smoking_status"]:
        r = one(ps, field=fld)
        put(
            f"perm.{fld}.folds_top2",
            r["folds_top2"],
            f,
            f"field={fld}",
            f"folds (of 25) where {fld} ranks in the top two",
        )
        put(f"perm.{fld}.ap_drop_mean", r["ap_drop_mean"], f, f"field={fld}", f"mean AP drop when {fld} is permuted")
    put("perm.fields_interval_above_0", int((ps["ap_drop_nb_lo"] > 0).sum()), f, "ap_drop_nb_lo > 0",
        "fields whose corrected AP-drop interval excludes 0")  # fmt: skip
    f = "results/experimental_v4/run.json"
    put("v4.test_rows_used", jsn(f)["test_rows_used"], f, "test_rows_used", "held-out rows read by experimental_v4")

    # uncertainty of the subgroup findings under the survey design (scripts/subgroup_uncertainty.py)
    f = "results/subgroup_uncertainty_v1/subgroup_intervals.csv"
    ui = csv(f)
    for stat, k in [("recall difference, high minus others", "income_diff"), ("recall, never-smoking cases", "never"),
                    ("O/E, age 18-49", "oe_18_49"), ("O/E, age 65-74", "oe_65_74")]:  # fmt: skip
        r = one(ui, statistic=stat)
        cols = ["estimate", "independent_lo", "independent_hi", "psu_boot_lo", "psu_boot_hi", "weighted_estimate",
                "weighted_psu_boot_lo", "weighted_psu_boot_hi", "width_ratio_psu_vs_independent"]  # fmt: skip
        if k == "income_diff":
            cols += ["bonferroni_newcombe_lo", "bonferroni_newcombe_hi"]
        for c in cols:
            put(f"uncert.{k}.{c}", r[c], f, f"statistic={stat}, column={c}", f"{stat}: {c}")
    f = "results/subgroup_uncertainty_v1/run.json"
    run = jsn(f)
    put("uncert.test_rows_used", run["test_rows_used"], f, "test_rows_used", "held-out rows read")
    put("uncert.recount_all_match", run["recount_all_match"], f, "recount_all_match", "every reported number recounted")
    put("uncert.high_same_flag_all_reps", run["high_income_cases_same_flag_in_all_5_repetitions"], f,
        "high_income_cases_same_flag_in_all_5_repetitions", "share of high-income cases flagged identically in all 5 repetitions")  # fmt: skip
    put("uncert.psus", run["psus"], f, "psus", "PSUs among training rows")
    f = "results/subgroup_uncertainty_v1/income_gap_by_repetition.csv"
    gr = csv(f)
    put(
        "uncert.income_diff_rep_min",
        gr["difference"].min(),
        f,
        "min(difference)",
        "high minus others, lowest repetition",
    )
    put(
        "uncert.income_diff_rep_max",
        gr["difference"].max(),
        f,
        "max(difference)",
        "high minus others, highest repetition",
    )


def v(key):
    return VALUES[key]["value"]


def master_table():
    """One row per experiment. Numbers are looked up in VALUES or read from the cited file; text fields describe the
    design (from each experiment's run.json / config / script docstring) and the recorded decision."""
    nT, cT = v("cohort.train.rows"), v("cohort.train.cases")
    train = f"corrected cohort, training split ({nT:,} rows, {cT} cases)"
    cv25 = "5 participant-grouped stratified folds x 5 repetitions (seeds 42-46), training rows"
    rows = [
        dict(id="E1", objective="screen model families and class weighting (library defaults)", dataset=train,
             feature_set=f"{v('e1.features')}-column development set (incl. COPD, self-rated health, BMI, current/former smoking, 3 regional variables)",
             model="LR, tree, RF, extra trees, HGB, XGBoost, balanced RF", variants=f"{v('e1.variants')} model variants + prior-only baseline + comparator rule",
             validation="5 participant-grouped folds, seed 42 (= final_v1 repetition 0), no tuning",
             ap=f"{v('e1.ap_min'):.3f}-{v('e1.ap_max'):.3f}", roc_auc=f"{v('e1.roc_min'):.3f}-{v('e1.roc_max'):.3f}", calibration="not recorded",
             decision="exploratory; shortlist LR, balanced RF, XGBoost for E2", reason="differences within one fold SD; weighting did not improve ranking",
             comparable="rows and folds yes; feature set no (closest: final_v1 full-set CV)", source="results/modelling/model_comparison.csv"),
        dict(id="E2", objective="nested tuning of the shortlist", dataset=train, feature_set="as E1", model="LR, balanced RF, XGBoost",
             variants=f"3 models, {v('e2.n_iter')} random configurations each", validation=f"nested: 5 outer folds (seed 42) x {v('e2.inner_splits')} inner",
             ap=f"{v('e2.logreg.ap'):.3f} / {v('e2.brf.ap'):.3f} / {v('e2.xgb.ap'):.3f}",
             roc_auc=f"{v('e2.logreg.roc_auc'):.3f} / {v('e2.brf.roc_auc'):.3f} / {v('e2.xgb.roc_auc'):.3f}", calibration="not recorded",
             decision="no tuned model adopted", reason="tuning did not beat the E1 defaults beyond fold SD; pooled AP invalid across fold scales",
             comparable="as E1", source="results/modelling/e2_model_summary.csv"),
        dict(id="E3", objective="operating points on outer folds", dataset=train, feature_set="as E1", model="E2 models + comparator rule",
             variants="thresholds 0.5, max F1, recall 0.60 (chosen on inner predictions)", validation="as E2",
             ap="n/a (decisions)", roc_auc="n/a",
             calibration=f"LR at 0.5 flags nobody in {int(v('e3.logreg.fixed_0.5.folds_flagging_nobody'))}/5 folds",
             decision="recall-target threshold chosen on training predictions", reason=f"a 0.5 threshold is far above almost every predicted risk at {100 * v('cohort.prevalence'):.2f}% prevalence",
             comparable="as E1", source="results/modelling/e3_summary.csv"),
        dict(id="final_v1 CV", objective="pre-specified model and feature-set comparison", dataset=train,
             feature_set=f"reduced ({v('final_v1.input_fields')} fields, {v('final_v1.matrix_columns')} matrix columns; primary); full, age only, age + smoking (sensitivity)", model="L2 LR (C by log-loss), XGBoost",
             variants=f"{v('cv.analyses')} analyses", validation=f"nested: {cv25}; C chosen by inner log-loss",
             ap=f"{v('cv.logreg_reduced.ap_mean'):.4f} (reduced LR); {v('cv.logreg_full.ap_mean'):.4f} (full LR)",
             roc_auc=f"{v('cv.logreg_reduced.roc_auc_mean'):.3f}; {v('cv.logreg_full.roc_auc_mean'):.3f}",
             calibration=f"O/E {v('cv.logreg_reduced.oe_ratio_mean'):.3f}, slope {v('cv.logreg_reduced.cal_slope_mean'):.2f} (reduced LR)",
             decision="reduced LR approved as final_v1", reason="pre-specified; XGBoost not better and less well calibrated; full set raises reverse-causation concern",
             comparable="reference", source="results/final_v1/cv/summary.csv"),
        dict(id="final_v1 test", objective="single held-out evaluation", dataset=f"test split ({v('cohort.test.rows'):,} rows, {v('cohort.test.cases')} cases)",
             feature_set="reduced (primary); full, XGBoost (sensitivity)", model="frozen final_v1 artifacts", variants="3 frozen models",
             validation=f"one evaluation ({v('test.evaluated_utc')[:10]}); row and PSU bootstrap",
             ap=f"{v('test.lr_reduced.ap'):.4f} ({v('test.lr_reduced.ap_psu_lo'):.4f}-{v('test.lr_reduced.ap_psu_hi'):.4f})",
             roc_auc=f"{v('test.lr_reduced.roc_auc'):.3f}", calibration=f"O/E {v('test.lr_reduced.oe_ratio'):.3f}, slope {v('test.lr_reduced.cal_slope'):.2f}",
             decision="reported; never used for selection", reason="protected; not repeated", comparable="different rows (held out)",
             source="results/final_v1/test/test_metrics.csv"),
        dict(id="rare_event_v1", objective="class-imbalance strategies on final_v1's design", dataset=train, feature_set="reduced",
             model="LR, RF, XGBoost; weighting, resampling, recalibration", variants=f"{v('rare.strategies')} strategies + majority baseline + rule",
             validation=f"{cv25}; thresholds on 3 inner folds", ap=f"{v('rare.ap_min'):.4f}-{v('rare.ap_max'):.4f}", roc_auc=f"{v('rare.roc_min'):.3f}-{v('rare.roc_max'):.3f}",
             calibration=f"weighting and resampling: O/E down to {v('rare.lr_balanced.oe_ratio_mean'):.3f}", decision="unweighted LR kept",
             reason="no strategy improved AP, log-loss or decisions at equal recall", comparable="yes (same rows, folds, features)",
             source="results/rare_event_v1/strategy_summary.csv"),
        dict(id="rare_event_v1 regional", objective="add 3 regional variables", dataset=train, feature_set="reduced + PM2.5, regional smoking, regional incidence",
             model="final_v1 LR spec", variants="1", validation=cv25,
             ap=f"{v('regional.ap_diff_mean'):+.4f} vs final_v1 spec ({v('regional.ap_nb_lo'):+.4f} to {v('regional.ap_nb_hi'):+.4f})", roc_auc=f"{v('regional.roc_auc'):.3f}",
             calibration="log-loss unchanged", decision="not adopted", reason="corrected interval includes 0; 20 region-year values; ecological; needs new data",
             comparable="yes", source="results/rare_event_v1/paired_nadeau_bengio.csv"),
        dict(id="experimental_v2", objective="does a flexible age term fix age-band calibration?", dataset=train, feature_set="reduced with age as restricted cubic spline",
             model="final_v1 LR spec", variants="3, 4, 5 knots", validation=cv25, ap=f"within {v('spline.max_abs_ap_diff'):.4f} of final_v1 spec", roc_auc=f"within {v('spline.max_abs_roc_diff'):.3f}",
             calibration=f"O/E 18-49 up to {v('spline.rcs5.oe_18_49'):.2f} (5 knots)", decision="not adopted",
             reason="no spline improved out-of-fold log-loss (pre-stated criterion)", comparable="yes", source="results/experimental_v2/age_spline_summary.csv"),
        dict(id="experimental_v3", objective="age x smoking; decomposition of the regional gain", dataset=train,
             feature_set="reduced + one addition", model="final_v1 LR spec", variants=f"{v('v3.specifications')} specifications", validation=cv25,
             ap=f"age x smoking {v('v3.age_x_smoking.ap_diff_mean'):+.4f}", roc_auc=f"within {v('v3.max_abs_roc_diff'):.3f}",
             calibration=f"O/E 18-49 stays {v('v3.age_x_smoking.oe_18_49'):.2f}", decision="not adopted",
             reason="no specification distinguishably better", comparable="yes", source="results/experimental_v3/spec_summary.csv"),
        dict(id="experimental_v4", objective="age-band indicators (calibration experiment); income and importance stability", dataset=train,
             feature_set="reduced + one-hot age bands (4 report bands or 7 ten-year bands)", model="final_v1 LR spec", variants=f"{v('v4.candidates')} candidates",
             validation=cv25,
             ap=f"{v('v4.band4.ap_diff_mean'):+.4f} / {v('v4.decade.ap_diff_mean'):+.4f}", roc_auc=f"within {v('v4.max_abs_roc_diff'):.3f}",
             calibration=f"O/E 18-49 {v('v4.band4.oe_18_49'):.2f} / {v('v4.decade.oe_18_49'):.2f}; slope {v('v4.band4.cal_slope_mean'):.2f} / {v('v4.decade.cal_slope_mean'):.2f}",
             decision="not adopted", reason="log-loss not distinguishably better; post hoc; band O/E partly circular; slope lower",
             comparable="yes", source="results/experimental_v4/ageband_candidates_summary.csv"),
    ]  # fmt: skip
    for r in rows:
        src(r["source"])
    return pd.DataFrame(rows)


def main():
    build()
    old = OUT / "verified_results.json"
    if old.exists() and "--accept-changed-sources" not in sys.argv:
        prev = json.loads(old.read_text())["sources"]
        changed = sorted(k for k in SOURCES if k in prev and not same_content(k, prev[k]))
        if changed:
            sys.exit("source files changed since the registry was built (explain, then rerun with "
                     "--accept-changed-sources):\n  " + "\n  ".join(changed))  # fmt: skip
    mt = master_table()
    OUT.mkdir(parents=True, exist_ok=True)
    reg = {
        "schema": 1,
        "built_utc": pd.Timestamp.now("UTC").isoformat(timespec="seconds"),
        "built_by": "scripts/build_results_registry.py",
        "note": "Derived from saved outputs; nothing is re-computed or typed in. Historical outputs are never modified.",
        "sources": dict(sorted(SOURCES.items())),
        "values": VALUES,
        "experiments": mt.to_dict(orient="records"),
    }
    (OUT / "verified_results.json").write_text(json.dumps(reg, indent=1, allow_nan=False) + "\n")
    mt.to_csv(OUT / "experiment_master_table.csv", index=False)
    cols = [
        "id",
        "objective",
        "feature_set",
        "variants",
        "validation",
        "ap",
        "roc_auc",
        "calibration",
        "decision",
        "reason",
    ]
    md = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    md += ["| " + " | ".join(str(r[c]).replace("|", "/") for c in cols) + " |" for _, r in mt.iterrows()]
    (OUT / "experiment_master_table.md").write_text(
        "# Master experiment table (generated by scripts/build_results_registry.py; do not edit)\n\n"
        "All rows use the corrected training split unless stated. E1-E3 used a different (37-column) feature set and a\n"
        "single 5-fold split, so their AP is comparable with final_v1's full-set CV, not with the approved reduced model.\n\n"
        + "\n".join(md)
        + "\n"
    )
    print(f"{len(VALUES)} values from {len(SOURCES)} sources; {len(mt)} experiments -> {OUT}")


if __name__ == "__main__":
    main()
