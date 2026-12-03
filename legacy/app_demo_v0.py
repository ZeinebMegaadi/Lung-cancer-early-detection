"""
Research demonstration app.   python -m streamlit run app.py

Reads saved files only: models/demo_logreg.* (from scripts/demo_model.py train) and results/modelling/ (E1, E2).
Never trains a model and never loads the held-out test rows. Missing files show a notice instead of failing.
"""
import json
import os
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "scripts"))
from demo_model import AGE_MAX, AGE_MIN, CONDITIONS, OPTIONS, encode, explain, load_demo, regional_table  # noqa: E402

RESULTS = Path(os.environ.get("DEMO_RESULTS_DIR", ROOT / "results" / "modelling"))   # env vars: used by the tests
MODELS = Path(os.environ.get("DEMO_MODEL_DIR", ROOT / "models"))

DISCLAIMER = ("This is an academic research prototype trained on survey data to explore associations with reported "
              "lifetime lung-cancer history. It is not a diagnostic tool, does not predict future cancer incidence, "
              "and must not be used for medical decisions.")
NAMES = {"logreg": "Logistic regression", "brf": "Balanced random forest", "xgb": "XGBoost",
         "uspstf_proxy": "USPSTF age/ever-smoking proxy (incomplete)", "dummy": "Prevalence-only baseline"}

st.set_page_config(page_title="Lung-cancer history: research demo", layout="wide")


@st.cache_data
def csv(path):
    return pd.read_csv(path) if Path(path).exists() else None


@st.cache_data
def config(path):
    return json.loads(Path(path).read_text()) if Path(path).exists() else None


@st.cache_resource
def model(models_dir):
    try:
        return load_demo(Path(models_dir))
    except FileNotFoundError:
        return None, None


def pm(mean, sd):
    return f"{mean:.3f} ± {sd:.3f}"


cfg = config(str(RESULTS / "experiment_config.json"))
pipe, meta = model(str(MODELS))

st.title("Identifying adults with a recorded lung-cancer history")
st.caption("CS434 Data Science research project · NHIS 2019–2023 · MedTech – Mediterranean Institute of Technology")
st.warning(DISCLAIMER)

tab_overview, tab_score, tab_compare, tab_figs, tab_methods = st.tabs(
    ["Overview", "Research score demo", "Model comparison", "Figures", "Methods & limitations"])

# ---------------------------------------------------------------- overview
with tab_overview:
    st.header("Project overview")
    st.markdown(
        "**Objective.** Explore how well survey-reported personal, health and regional characteristics separate adults "
        "who report ever having been told they had lung cancer from those who do not, and compare machine-learning "
        "models with an age/ever-smoking screening-style rule.\n\n"
        "**Data.** US National Health Interview Survey (NHIS) adult files 2019–2023, one row per adult, joined with "
        "regional air-quality (EPA), smoking-prevalence (BRFSS) and lung-cancer incidence (US Cancer Statistics) "
        "by Census region and survey year.\n\n"
        "**Target.** `lung_cancer = 1` if the adult was ever told by a doctor they had cancer (`CANEV_A`) and the "
        "cancer was lung cancer (`LUNGCAN_A`); 0 if never told of any cancer or told of another cancer; unknown "
        "answers removed.")
    pop = (cfg or {}).get("config", {}).get("expected_population")
    if pop:
        st.subheader("Population-corrected modelling dataset")
        st.table(pd.DataFrame({"Rows": [pop["all"][0], pop["train"][0], pop["test"][0]],
                               "Cases": [pop["all"][1], pop["train"][1], pop["test"][1]],
                               "Use": ["all adults (one row per participant)", "all model development (CV)",
                                       "held out; not yet evaluated"]},
                              index=["All", "Training", "Test"]).style.format({"Rows": "{:,}"}))
        st.caption("Counts are checked against the data every time the modelling pipeline loads it. The 10,401 "
                   "2020 re-interview rows of 2019 adults are excluded (see Methods).")
    else:
        st.info("results/modelling/experiment_config.json not found: dataset counts unavailable.")
    st.subheader("Lifetime history is not future cancer")
    st.markdown(
        "- The outcome is a **lifetime history** reported in a cross-sectional survey. Cases are people living with "
        "or after lung cancer (median 3 years since diagnosis), not people who will develop it.\n"
        "- Many inputs were measured **after** the diagnosis (current smoking status, self-rated health, BMI), so "
        "the models learn associations with having had lung cancer, partly including its consequences.\n"
        "- Nothing here estimates anyone's chance of developing lung cancer, and nothing was validated for screening "
        "or diagnosis.")

# ---------------------------------------------------------------- research score
with tab_score:
    st.header("Interactive research score")
    if pipe is None:
        st.info("The demonstration model is not available. Create it with `python scripts/demo_model.py train` "
                "(about 30 seconds, training rows only), then reload this page.")
    else:
        p = meta["params"]
        st.markdown(
            f"**Model:** L1-penalised logistic regression (`liblinear`, C = {p['C']:.1f}, no class weighting) with "
            f"median imputation and standardisation inside one saved scikit-learn pipeline, fitted on the "
            f"{meta['training_rows']:,} training adults ({meta['training_cases']} cases). Configuration: E2 "
            f"config {meta['e2_config_id']}, the one selected in {meta['outer_folds_choosing_it']} of 5 E2 outer "
            f"folds when configurations that did not converge are excluded. **Demonstration model**: not the locked "
            f"final model and not evaluated on the held-out test set.")
        reg = regional_table()
        with st.form("profile"):
            c1, c2, c3 = st.columns(3)
            with c1:
                st.markdown("**Demographics**")
                age_unknown = st.checkbox("Age unknown")
                age = st.number_input(f"Age ({AGE_MIN}–{AGE_MAX}; 85 = 85 or older)", AGE_MIN, AGE_MAX, 60, step=1,
                                      disabled=False)
                sex = st.selectbox("Sex", OPTIONS["sex"])
                race = st.selectbox("Race / ethnicity", OPTIONS["race_ethnicity"])
                edu = st.selectbox("Education", OPTIONS["education"])
                inc = st.selectbox("Family income vs poverty line", OPTIONS["income_group"],
                                   help="High = 4+ times, Middle = 2–4, Low = 1–2, Below poverty = under 1")
            with c2:
                st.markdown("**Smoking and health**")
                smk = st.selectbox("Cigarette smoking", OPTIONS["smoking_status"])
                ecig = st.selectbox("Ever used an e-cigarette", OPTIONS["ever_ecigarette"])
                gh = st.selectbox("Self-rated general health", OPTIONS["general_health"])
                bmi = st.selectbox("BMI category", OPTIONS["bmi_category"])
                cond = {c: st.checkbox(lbl) for c, lbl in zip(CONDITIONS, [
                    "Ever told COPD, emphysema or chronic bronchitis", "Ever had asthma",
                    "Ever told high blood pressure", "Ever told coronary heart disease", "Ever told diabetes"])}
            with c3:
                st.markdown("**Region and survey year**")
                region = st.selectbox("US Census region", OPTIONS["region"])
                year = st.selectbox("Survey year", OPTIONS["year"])
                st.caption("The three regional features (PM2.5, adult smoking rate, registry lung-cancer incidence) "
                           "are looked up for the chosen region and year, exactly as in training.")
            submitted = st.form_submit_button("Compute research score", type="primary")

        if submitted:
            rec = {"age": None if age_unknown else float(age), "sex": sex, "race_ethnicity": race, "education": edu,
                   "income_group": inc, "general_health": gh, "bmi_category": bmi, "smoking_status": smk,
                   "ever_ecigarette": ecig, "region": region, "year": int(year),
                   **{c: "Yes" if v else "No" for c, v in cond.items()}}
            try:
                x = encode(rec, meta["features"], reg)
            except ValueError as e:
                st.error(f"Input rejected: {e}")
            else:
                score = float(pipe.predict_proba(x)[0, 1])
                base = meta["training_prevalence"]
                pct = 100 * np.searchsorted(meta["training_score_quantiles"], score) / 1000
                st.markdown(f"### Research score: {score:.2%}")
                st.markdown(
                    f"- Estimated probability, **in the NHIS training sample**, that an adult with these answers "
                    f"reports a lifetime lung-cancer history. Training-sample prevalence: {base:.2%}.\n"
                    f"- This profile's score is **{score / base:.1f}×** the training prevalence and higher than about "
                    f"**{min(pct, 100):.0f}%** of training adults' scores (in-sample, descriptive only).\n"
                    f"- Regional values used: PM2.5 {x[0, meta['features'].index('pm25_mean')]:.2f} µg/m³, adult "
                    f"smoking {x[0, meta['features'].index('smoking_rate')]:.1f}%, incidence "
                    f"{x[0, meta['features'].index('lung_cancer_incidence')]:.1f} per 100,000."
                    + ("\n- Age unknown: replaced by the training median age "
                       f"({meta['age_imputation_median']:.0f}) inside the pipeline, as in training." if age_unknown
                       else ""))
                c = explain(pipe, x, meta["features"])
                c = c.reindex(c["contribution"].abs().sort_values(ascending=False).index).head(10)
                c["direction"] = np.where(c["contribution"] > 0, "raises score", "lowers score")
                chart = alt.Chart(c).mark_bar(cornerRadiusEnd=3).encode(
                    x=alt.X("contribution:Q", title="Contribution to log-odds vs the average training adult"),
                    y=alt.Y("label:N", sort=None, title=None, axis=alt.Axis(labelLimit=420, labelOverlap=False),
                            scale=alt.Scale(paddingInner=0.35)),
                    color=alt.Color("direction:N", scale=alt.Scale(domain=["raises score", "lowers score"],
                                                                   range=["#D1603D", "#2F6690"]),
                                    legend=alt.Legend(title=None, orient="bottom")),
                    tooltip=[alt.Tooltip("label:N", title="Input"),
                             alt.Tooltip("contribution:Q", title="Log-odds contribution", format="+.3f")],
                ).properties(height=alt.Step(30),
                             title="Inputs that moved this score most (model associations, not causes)")
                st.altair_chart(chart, width="stretch")
        st.markdown(
            "**How to read this.** The score reflects patterns the model learned from adults who *report* a lung-cancer "
            "history in NHIS. It is not a diagnosis, not a screening result and not a chance of developing cancer. "
            "There are no risk categories: no threshold has been chosen or validated (threshold analysis is planned "
            "as E3).\n\n"
            "**Limitations of this demo.** The form offers only the categories used in training; for sex, self-rated "
            "health and the five conditions training coded the few unknown answers (under 0.25%) as the reference "
            "category or 'No', so the form offers no 'Unknown' there. Several inputs may be consequences of a "
            "diagnosis. Probabilities follow the unweighted NHIS sample (0.41% prevalence), not the US population "
            "(about 0.31% survey-weighted). The model has not been evaluated on the held-out test set.")

# ---------------------------------------------------------------- model comparison
with tab_compare:
    st.header("Model comparison (cross-validation on training adults)")
    st.markdown(
        "**Why average precision (AP).** Only about 0.4% of adults are cases. Accuracy would reward predicting "
        "'no' for everyone (99.6%), and ROC-AUC can look high while almost every flagged adult is a non-case. AP "
        "summarises precision across all recall levels, and its no-skill value equals the prevalence (about 0.004), "
        "so it is the primary metric; ROC-AUC is secondary. AP here is scikit-learn's `average_precision_score` "
        "(step-wise), not a trapezoidal PR-AUC.")
    e2s, e2f = csv(str(RESULTS / "e2_model_summary.csv")), csv(str(RESULTS / "e2_outer_folds.csv"))
    if e2s is not None and e2f is not None:
        st.subheader("E2 – nested cross-validation of the tuned shortlist (primary comparison)")
        n = e2f[e2f["model"] == "logreg"][["n_val", "positives"]]
        st.caption(f"5 outer folds, participant-grouped; each fold holds {int(n['n_val'].min()):,} adults with "
                   f"{int(n['positives'].min())}–{int(n['positives'].max())} cases. Each model was re-tuned inside "
                   "every outer fold (20 configurations × 3 inner folds) and scored once on its outer fold.")
        t = e2s.set_index("model")
        st.dataframe(pd.DataFrame({
            "Outer-fold AP (mean ± SD)": [pm(t.at[m, "outer_ap_mean"], t.at[m, "outer_ap_sd"]) for m in t.index],
            "AP range over folds": [f"{t.at[m, 'outer_ap_min']:.3f}–{t.at[m, 'outer_ap_max']:.3f}" for m in t.index],
            "ROC-AUC (mean ± SD)": [pm(t.at[m, "outer_roc_auc_mean"], t.at[m, "outer_roc_auc_sd"]) for m in t.index],
            "Survey-weighted AP (sensitivity)": [pm(t.at[m, "outer_ap_w_mean"], t.at[m, "outer_ap_w_sd"])
                                                 for m in t.index],
        }, index=[NAMES.get(m, m) for m in t.index]), width="stretch")
        folds = e2f.pivot(index="model", columns="outer_fold", values="ap").loc[t.index]
        folds.index = [NAMES.get(m, m) for m in folds.index]
        folds.columns = [f"Fold {int(c)}" for c in folds.columns]
        st.markdown("**AP in each outer fold**")
        st.dataframe(folds.style.format("{:.3f}"), width="stretch")
        st.info(
            "**Read with caution.** XGBoost has the highest mean, but the differences between the three models "
            "(about 0.004) are small next to the fold-to-fold spread (SD 0.011–0.016) and rest on 5 folds of about 92 "
            "cases each, so the models are **not conclusively ranked**. The three families were shortlisted from E1 "
            "on the same training adults, so E2 retains that selection optimism. Pooled out-of-fold AP is not "
            "shown: the selected configuration changes between folds, so pooled scores are not comparable.")
        pw = csv(str(RESULTS / "e2_pairwise.csv"))
        if pw is not None:
            with st.expander("Paired fold-by-fold AP differences"):
                st.dataframe(pw.assign(a=pw["a"].map(NAMES), b=pw["b"].map(NAMES)).rename(columns={
                    "a": "Model A", "b": "Model B", "ap_diff_by_fold": "A − B by fold", "mean_diff": "Mean",
                    "sd_diff": "SD", "folds_a_higher": "Folds A higher"}), width="stretch", hide_index=True)
    else:
        st.info("E2 result files not found in results/modelling/.")

    e1 = csv(str(RESULTS / "model_comparison.csv"))
    if e1 is not None:
        st.subheader("E1 – exploratory screen with default settings (16 variants)")
        keep = ["logreg:unweighted", "logreg:moderate", "logreg:balanced", "brf:undersampled", "xgb:unweighted",
                "xgb:moderate", "xgb:balanced", "uspstf_proxy:rule", "dummy:prior"]
        d = e1[(e1["analysis"] == "primary") & e1["variant"].isin(keep)].set_index("variant").loc[keep]
        st.caption(f"Grouped 5-fold CV on {int(d['n_rows'].iloc[0]):,} training adults ({int(d['n_cases'].iloc[0])} "
                   "cases). Weighting: unweighted, moderate (√ratio) or balanced positive-class weight; Balanced RF "
                   "undersamples. All 16 variants are in results/modelling/model_comparison.csv.")
        st.dataframe(pd.DataFrame({
            "AP by fold (mean ± SD)": [pm(r.ap_fold_mean, r.ap_fold_sd) for r in d.itertuples()],
            "Pooled out-of-fold AP": [f"{v:.3f}" for v in d["ap_pooled"]],
            "ROC-AUC by fold (mean ± SD)": [pm(r.roc_auc_fold_mean, r.roc_auc_fold_sd) for r in d.itertuples()],
            "Survey-weighted AP (sensitivity)": [f"{v:.3f}" for v in d["ap_pooled_w"]],
        }, index=[f"{NAMES[v.split(':')[0]]} · {v.split(':')[1]}" for v in d.index]), width="stretch")
        st.caption("The USPSTF proxy flags adults aged 50–80 who ever smoked. It is incomplete: NHIS lacks the "
                   "pack-years (≥ 20) and years-since-quitting (≤ 15) the 2021 USPSTF recommendation also requires, so "
                   "it over-includes. It is a reference rule, not a trained model.")
    else:
        st.info("E1 result file (model_comparison.csv) not found in results/modelling/.")

# ---------------------------------------------------------------- figures
with tab_figs:
    st.header("Figures (generated by scripts/modelling.py from the saved E1/E2 results)")
    figs = [("e1_pr_curves.png", "E1 precision–recall curves (pooled out-of-fold, best weighting per family). The "
             "dashed line is the prevalence, i.e. the AP of a model with no skill."),
            ("e1_roc_curves.png", "E1 ROC curves. The star is the USPSTF age/ever-smoking proxy's single operating "
             "point."),
            ("e2_outer_ap.png", "E2 outer-fold AP of the tuned models (filled) next to the E1 default variants on the "
             "same folds (hollow)."),
            ("e1_ap_by_fold.png", "E1 summary: AP of all 16 variants, the proxy and the baseline in each fold."),
            ("e1_time_vs_ap.png", "E1 cost against AP: mean fit time per fold under parallel load.")]
    cols = st.columns(2)
    for i, (f, cap) in enumerate(figs):
        with cols[i % 2]:
            path = RESULTS / "figures" / f
            if path.exists():
                st.image(str(path), caption=cap, width="stretch")
            else:
                st.info(f"{f} not found.")

# ---------------------------------------------------------------- methods
with tab_methods:
    st.header("Methods and limitations")
    st.markdown("""
**Population correction.** The 2020 NHIS file re-interviews 10,415 adults already in the 2019 file (CDC
`adultlong20`). Their 2020 rows are removed so that each person appears once (CDC's guidance for pooled
cross-sectional analysis). The modelling data has 139,527 adults (570 cases); the published train/test labels are unchanged.

**Participant-grouped cross-validation.** Folds are stratified and grouped by participant, so no person's data can sit in
both the fitting and the scoring part of a fold. E2 nests 3 inner folds, built only from each outer-training part,
inside 5 outer folds.

**Training-only preprocessing.** Median imputation of age and the logistic-regression standardisation are part of each
model pipeline, so they are re-fitted on the training part of every fold. Class ratios for weighting are counted
inside every fit.

**Class imbalance.** Around 1 case per 240 adults. Compared: no weighting, moderate (√ratio) and balanced positive
weights, XGBoost `scale_pos_weight`, and a Balanced Random Forest that undersamples non-cases in every tree. SMOTE was
not used: most features are 0/1 dummies, and interpolating between them creates profiles that cannot exist.

**Survey weights.** NHIS weights (pooled over 5 years, with CDC's partial-sample weight for 2020) describe the US
population. Models are trained unweighted. Weighted metrics are reported as a sensitivity analysis only, not as a
design-based validation (survey strata and clusters are not used in the cross-validation).

**Reverse causation and survivor bias.** The cases are survivors (median 3 years after diagnosis, 28% within one year).
Among former-smoker cases with dated quitting (2020 and 2022), about a third quit in or after their diagnosis year.
Self-rated health, BMI and COPD may also follow from the cancer. Ablations planned for E4 will show how much the
models rely on these inputs; they cannot prove the absence of reverse causation.

**Not a prospective early-detection system.** The data are cross-sectional and the outcome is a past diagnosis, so the
models identify people *with a recorded history*. Predicting future cancer would need prospective follow-up data.

**Status.** E1 (screen) and E2 (nested tuning) are complete. Thresholds (E3), feature ablations (E4) and the single
held-out test evaluation (27,962 adults, 111 cases) have **not** been run, so no performance number on this page is a
test-set result.

**Convergence audit (open item).** In E2, some elastic-net (`saga`) logistic-regression configurations raised
convergence warnings in their inner-fold fits. The audit found that only one *selected* configuration was affected
(outer fold 2). Its outer refit converged, and its predictions match those of a converged model. A convergence-aware
selection policy (configurations that do not converge cannot be selected) has been **proposed but not yet
implemented or approved** in the research pipeline; the E2 results shown are the original ones. The demonstration
model's configuration was chosen by applying that proposed rule to the saved E2 inner results.
""")
    if meta:
        with st.expander("Demonstration model metadata"):
            st.json({k: meta[k] for k in ("status", "selection_rule", "e2_config_id", "params",
                                          "policy_choice_per_outer_fold", "configs_excluded_by_convergence_policy",
                                          "seed", "training_rows", "training_cases", "rows_used", "versions",
                                          "limitations", "created_utc")})
