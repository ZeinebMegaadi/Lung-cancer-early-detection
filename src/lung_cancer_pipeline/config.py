"""Every fixed setting of the final pipeline. Changing a value here is a methodology change: record it in
docs/methodology.md and bump RUN_VERSION."""
import os
from pathlib import Path

ROOT = Path(os.environ.get("LCP_ROOT", Path(__file__).resolve().parents[2]))
RAW = ROOT / "data" / "raw" / "nhis"
CLEAN = ROOT / "data" / "clean"
PROCESSED = ROOT / "data" / "processed"
COHORT_FILE = PROCESSED / "cohort.csv.gz"

RUN_VERSION = "final_v1"
RESULTS = ROOT / "results" / RUN_VERSION
MODELS = ROOT / "models" / RUN_VERSION

SEED = 42
YEARS = [2019, 2020, 2021, 2022, 2023]

# corrected population: [rows, cases]; data.build_cohort() asserts these
EXPECTED = {"all": (139527, 570), "train": (111565, 459), "test": (27962, 111), "rows_2020": 21112}

# ---------------------------------------------------------------- input schema (raw fields, as a person would answer)
# "Unknown" = refused / not ascertained / don't know. Missing answers are mapped to it in training and inference alike.
YES_NO = ["No", "Yes", "Unknown"]
CATEGORIES = {
    "sex": ["Female", "Male", "Unknown"],
    "race_ethnicity": ["White", "Hispanic", "Black", "Asian", "AIAN", "AIAN and other", "Other or multiple"],
    "education": ["Less than high school", "High school / GED", "Some college", "Bachelor", "Graduate", "Unknown"],
    "income_group": ["Below poverty", "Low", "Middle", "High"],
    "smoking_status": ["Never", "Former", "Current", "Unknown"],
    "ever_ecigarette": YES_NO,
    "asthma": YES_NO, "hypertension": YES_NO, "heart_disease": YES_NO, "diabetes": YES_NO,
    "copd": YES_NO,
    "general_health": ["Excellent", "Very good", "Good", "Fair", "Poor", "Unknown"],
    "bmi_category": ["Underweight", "Healthy", "Overweight", "Obese", "Unknown"],
}
AGE_RANGE = (18, 85)          # NHIS top-codes age at 85 ("85 or older"); None = unknown -> imputed in the pipeline
DERIVED = {"smoking_ever": "Ever (Current or Former) / Never / Unknown, from smoking_status"}

# ---------------------------------------------------------------- feature sets (model columns after derivation)
REDUCED = ["age", "sex", "race_ethnicity", "education", "income_group", "smoking_ever", "ever_ecigarette",
           "asthma", "hypertension", "heart_disease", "diabetes"]
FEATURE_SETS = {
    "age_only": ["age"],
    "age_smoking": ["age", "smoking_ever"],
    "reduced": REDUCED,                                                   # primary
    "full": [c for c in REDUCED if c != "smoking_ever"] + ["smoking_status", "copd", "general_health",
                                                            "bmi_category"],
}
FEATURE_SET_NOTES = {
    "age_only": "reference: age at interview only",
    "age_smoking": "reference: age + ever-smoking (Never / Ever / Unknown), the proxy rule's inputs",
    "reduced": "PRIMARY: reduced, less reverse-causation-prone feature set (not 'pre-diagnosis': age and smoking are "
               "measured at interview)",
    "full": "SENSITIVITY: reduced + COPD, self-rated health, BMI category and the Current/Former distinction, which "
            "may be consequences of a diagnosis",
}
REGIONAL_EXCLUDED = ["pm25_mean", "smoking_rate", "lung_cancer_incidence"]   # dropped from modelling (audit H4/C2)


def input_fields(feature_set):
    """Raw input fields a feature set needs (smoking_ever is derived from smoking_status)."""
    return [("smoking_status" if c == "smoking_ever" else c) for c in FEATURE_SETS[feature_set]]


# ---------------------------------------------------------------- models and validation
LR_C_GRID = [0.001, 0.01, 0.1, 1.0, 10.0, 100.0]
# C = lowest mean log-loss over the grouped selection folds (ties -> smaller C). Log-loss, not AP: AP is rank-based and
# blind to how much C shrinks the probabilities (the superseded AP rule gave the age-only model C = 0.001 and a
# calibration slope of 4.8; see results/final_v1/cv_superseded_ap_selection/README.md).
C_SELECTION = "mean log-loss over grouped folds of the training-side rows; ties -> smaller C"
XGB_PARAMS = dict(tree_method="hist", n_estimators=300, learning_rate=0.05, max_depth=4)   # E1 default, unweighted
CV = {"outer_splits": 5, "repeats": 5, "inner_splits": 3, "final_selection_splits": 5}
RECALL_TARGET = 0.60          # E3 design constant: about the USPSTF-age/ever-smoking proxy's recall (0.61)
PRIMARY = {"model": "logreg", "feature_set": "reduced", "operating_point": "recall_0.60"}
BOOTSTRAP = 2000

DISCLAIMER = ("Research-model output. The score is the model's estimated probability, in the unweighted NHIS 2019-2023 "
              "training sample, that an adult with these survey answers REPORTS HAVING EVER BEEN TOLD they had lung "
              "cancer. It is not a diagnosis, not a screening result and not a prediction of future cancer; it has no "
              "clinical validity and must not be used for medical decisions.")
