"""Optional presentation app (Streamlit).   python -m streamlit run app.py

Scores through lung_cancer_pipeline.predict: the same verified artifact, validation and pipeline as the CLI and the
FastAPI service. It has no preprocessing or model code of its own, never trains and never loads the test rows.
"""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from lung_cancer_pipeline import config as C
from lung_cancer_pipeline import predict
from lung_cancer_pipeline.model import contributions

st.set_page_config(page_title="Lung-cancer history: research model", layout="wide")
CV, TEST, FIG = C.RESULTS / "cv", C.RESULTS / "test", C.RESULTS / "figures"
HIST = C.ROOT / "results" / "modelling" / "figures"


@st.cache_resource
def model():
    try:
        return predict.load(C.MODELS)
    except FileNotFoundError:
        return None


def csv(p):
    return pd.read_csv(p) if Path(p).exists() else None


m = model()
st.title("Adults reporting a lung-cancer history: cross-sectional research model")
st.caption("CS434 Data Science · NHIS 2019–2023 · MedTech – Mediterranean Institute of Technology")
st.warning(C.DISCLAIMER)
t_over, t_score, t_res, t_hist = st.tabs(["Overview", "Research score", "Final results", "Historical E1–E3"])

with t_over:
    s = C.PROCESSED / "cohort_summary.json"
    if s.exists():
        s = json.loads(s.read_text())
        st.table(
            pd.DataFrame(
                {
                    "Adults": [s["rows"], s["by_split"]["train"]["rows"], s["by_split"]["test"]["rows"]],
                    "Cases": [s["cases"], s["by_split"]["train"]["cases"], s["by_split"]["test"]["cases"]],
                },
                index=["Corrected cohort", "Training (CV, final fit)", "Held-out test (evaluated once)"],
            )
        )
    st.markdown(
        "**What the model does.** It ranks adults by how closely their survey answers resemble those of adults who "
        "*report* having ever been told they had lung cancer (`CANEV_A = 1` and `LUNGCAN_A = 1`).\n\n"
        "**What it does not do.** It does not detect cancer early, diagnose it, or predict future cancer: the cases "
        "are survivors interviewed a median of 3 years after diagnosis, and the answers were given after it.\n\n"
        "**Primary model.** Unweighted L2 logistic regression on the *reduced, less reverse-causation-prone* feature "
        "set (age, sex, race/ethnicity, education, income, ever-smoking, e-cigarette use, asthma, hypertension, heart "
        "disease, diabetes)."
    )

with t_score:
    if m is None:
        st.info("No artifact in models/final_v1. Run `python -m lung_cancer_pipeline train` first.")
    else:
        sch = m.schema
        st.caption(
            f"Model {m.manifest['model_version']} · threshold "
            f"{m.manifest['thresholds'][m.manifest['operating_point']]:.4f} ({m.manifest['operating_point']})"
        )
        with st.form("rec"):
            cols = st.columns(3)
            rec = {}
            with cols[0]:
                unknown_age = st.checkbox("Age unknown")
                rec["age"] = (
                    None
                    if unknown_age
                    else float(st.number_input("Age at interview (85 = 85+)", *sch["age_range"], 60))
                )
            for i, (f, allowed) in enumerate(sch["categories"].items()):
                with cols[(i + 1) % 3]:
                    rec[f] = st.selectbox(f.replace("_", " ").capitalize(), allowed)
            go = st.form_submit_button("Score", type="primary")
        if go:
            try:
                out = predict.predict(m, [rec])[0]
            except ValueError as e:
                st.error(f"Input rejected: {e}")
            else:
                st.metric(
                    "Research score (probability, NHIS sample scale)",
                    f"{out['probability']:.2%}",
                    f"{out['ratio_to_training_prevalence']:.1f}× training prevalence",
                    delta_color="off",
                )
                st.write(out["interpretation"])
                X = pd.DataFrame([rec], columns=sch["fields"]).astype({"age": float})
                c, _ = contributions(m.pipe, X)
                top = c.iloc[0][c.iloc[0].abs().sort_values(ascending=False).index[:8]]
                st.bar_chart(top.rename("contribution to log-odds vs average training adult"), horizontal=True)
                st.caption("Associations learned from survey answers, not causes.")

with t_res:
    s = csv(CV / "summary.csv")
    if s is not None:
        st.subheader("Repeated grouped CV (training rows; 5 folds × 5 repetitions)")
        st.dataframe(
            s[
                [
                    "cohort",
                    "analysis",
                    "ap_mean",
                    "ap_sd",
                    "roc_auc_mean",
                    "roc_auc_sd",
                    "cal_slope_mean",
                    "oe_ratio_mean",
                    "scaled_brier_mean",
                ]
            ].round(4),
            hide_index=True,
        )
    t = csv(TEST / "test_metrics.csv")
    if t is not None:
        st.subheader("Held-out test set (evaluated once, frozen models)")
        st.dataframe(
            t[
                ["model", "subset", "n", "cases", "ap", "ap_row_lo", "ap_row_hi", "roc_auc", "cal_slope", "oe_ratio"]
            ].round(4),
            hide_index=True,
        )
    for f in sorted(FIG.glob("*.png")) if FIG.exists() else []:
        st.image(str(f), caption=f.stem)

with t_hist:
    st.caption("Historical experiments on the 37-feature set (results/modelling/, unchanged). Not the final method.")
    for f in ("e1_ap_by_fold.png", "e2_outer_ap.png", "e3_logreg_recall60_confusion_matrix.png"):
        if (HIST / f).exists():
            st.image(str(HIST / f), caption=f)
