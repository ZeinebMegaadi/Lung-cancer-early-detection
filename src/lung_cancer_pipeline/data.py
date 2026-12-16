"""Cohort construction and loading.

build_cohort() turns the midterm clean file (readable answers, one row per interview) plus the raw NHIS files into the
corrected modelling cohort, data/processed/cohort.csv.gz:
  - target recomputed from the raw codes (CANEV_A, LUNGCAN_A) and checked against the clean file;
  - one row per participant: the 2020 re-interviews of 2019 adults (CDC adultlong20) are dropped, the 2019 rows kept;
  - survey design: pooled weight (WTFA_A / 5; 2020: WTSA_P / 5), PSTRAT, PPSU (never used as features);
  - diagnosis timing: interview age - LUNGAGETC_A, for the recent-diagnosis sensitivity analysis;
  - the midterm train/test labels, unchanged;
  - expected counts asserted (config.EXPECTED).
load_cohort() returns training rows unless the caller explicitly asks for the held-out test rows.
"""

import hashlib
import json
import zipfile

import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedGroupKFold

from . import config as C

BINARY = ["ever_ecigarette", "asthma", "hypertension", "heart_disease", "diabetes", "copd"]
TEXT = ["sex", "race_ethnicity", "education", "income_group", "smoking_status", "general_health", "bmi_category"]
META = [
    "person_id",
    "participant",
    "year",
    "split",
    "lung_cancer",
    "pooled_weight",
    "pstrat",
    "ppsu",
    "psu",
    "n_cancers",
    "age_at_diagnosis",
    "years_since_dx",
    "dx_group",
    "dx_topcoded",
]


def target_from_codes(canev, lungcan):
    """1 = ever told lung cancer (CANEV_A 1 and LUNGCAN_A 1); 0 = never told any cancer (CANEV_A 2) or told another
    cancer (CANEV_A 1, LUNGCAN_A 2); NaN = unknown (7/8/9 codes), removed from the population."""
    canev, lungcan = np.asarray(canev, float), np.asarray(lungcan, float)
    t = np.full(len(canev), np.nan)
    t[canev == 2] = 0
    t[(canev == 1) & (lungcan == 2)] = 0
    t[(canev == 1) & (lungcan == 1)] = 1
    return t


def diagnosis_group(y, age, age_dx):
    """(years since diagnosis, group) per row, from the raw AGEP_A and LUNGAGETC_A codes.

    Both ages are top-coded at 85 ("85 or older"); 97/98/99 = not ascertained.
      'le2'      interview age < 85, diagnosis age < 85, 0 <= difference <= 2
      'gt2'      exact difference > 2, or interview age 85+ with 85 - diagnosis age > 2 (a lower bound, so certainly > 2)
      'unknown'  an age not ascertained; or interview age 85+ where the lower bound is <= 2 (cannot be classified);
                 or a negative difference (inconsistent answers)
      'non-case' everyone else
    years_since_dx is exact only for interview age < 85 (NaN otherwise)."""
    y, age, age_dx = (np.asarray(a, float) for a in (y, age, age_dx))
    case = y == 1
    valid = (age >= 18) & (age <= 85) & (age_dx >= 0) & (age_dx < 85)
    diff = age - age_dx
    exact = case & valid & (age < 85) & (diff >= 0)
    lower_bound_gt2 = case & valid & (age == 85) & (diff > 2)
    years = np.where(exact, diff, np.nan)
    group = np.where(
        ~case, "non-case", np.where(exact & (diff <= 2), "le2", np.where(exact | lower_bound_gt2, "gt2", "unknown"))
    )
    return years, group


def _read_zip_csv(path, cols=None):
    with zipfile.ZipFile(path) as z:
        name = [n for n in z.namelist() if n.lower().endswith(".csv")][0]
        d = pd.read_csv(z.open(name), usecols=(lambda c: c.upper() in cols) if cols else None)
    d.columns = d.columns.str.upper()
    return d


def raw_design():
    """Per raw interview: person_id, participant, re-interview flag, pooled weight, strata/PSU, target codes,
    ages. Same rules as scripts/modelling.survey_design (CDC 2020 Survey Description, Scenario 1; CDC 2023 Survey
    Description, Scenario 1)."""
    cols = {"HHX", "WTFA_A", "PSTRAT", "PPSU", "CANEV_A", "LUNGCAN_A", "AGEP_A", "LUNGAGETC_A", "NUMCAN_A"}
    frames = []
    for y in C.YEARS:
        d = _read_zip_csv(C.RAW / f"adult{str(y)[-2:]}csv.zip", cols)
        d["year"] = y
        frames.append(d)
    d = pd.concat(frames, ignore_index=True)
    try:
        part = _read_zip_csv(C.RAW / "adultpart20csv.zip")
        long = _read_zip_csv(C.RAW / "adultlong20csv.zip")
    except FileNotFoundError as e:
        raise SystemExit(
            f"{e.filename} missing: run `python scripts/download_data.py nhis` (downloads adultpart20csv.zip and "
            "adultlong20csv.zip from https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Datasets/NHIS/2020/)"
        ) from e
    d["person_id"] = d["year"].astype(str) + "_" + d["HHX"]
    is20 = d["year"] == 2020
    d["reinterview_2020"] = is20 & d["HHX"].isin(long["HHX_2020"])
    assert d["reinterview_2020"].sum() == len(long) == 10415
    d["participant"] = (
        d["person_id"]
        .map(dict(zip("2020_" + long["HHX_2020"], "2019_" + long["HHX_2019"], strict=True)))
        .fillna(d["person_id"])
    )
    w = d["WTFA_A"].where(~is20, d["HHX"].map(part.set_index("HHX_2020")["WTSA_P"]))
    d["pooled_weight"] = w.fillna(0.0) / len(C.YEARS)
    d["pstrat"], d["ppsu"] = d["PSTRAT"], d["PPSU"]
    d["psu"] = d["PSTRAT"].astype(str) + "_" + d["PPSU"].astype(str)
    return d


def build_cohort(write=True):
    """Build, verify and (optionally) write the corrected cohort. Returns the DataFrame."""
    clean = pd.read_csv(C.CLEAN / "nhis_lung_cancer_clean.csv")
    split = pd.read_csv(C.CLEAN / "nhis_lung_cancer_model_ready.csv", usecols=["person_id", "split"])
    assert (clean["person_id"] == split["person_id"]).all(), "clean and model-ready files out of order"
    clean["split"] = split["split"]
    raw = raw_design()
    d = clean.merge(raw.drop(columns="year"), on="person_id", how="left", validate="one_to_one")
    assert d["participant"].notna().all(), "clean rows without a raw NHIS record"

    # target: recomputed from the raw codes, must equal the clean file
    t = target_from_codes(d["CANEV_A"], d["LUNGCAN_A"])
    assert not np.isnan(t).any() and (t == d["lung_cancer"]).all(), "target differs from the raw codes"

    # one row per participant
    d = d[~d["reinterview_2020"]].reset_index(drop=True)
    y = d["lung_cancer"].to_numpy(int)
    for part, mask in {
        "all": np.ones(len(d), bool),
        "train": (d["split"] == "train").to_numpy(),
        "test": (d["split"] == "test").to_numpy(),
    }.items():
        got = (int(mask.sum()), int(y[mask].sum()))
        assert got == C.EXPECTED[part], f"{part}: {got} != expected {C.EXPECTED[part]}"
    assert (d["year"] == 2020).sum() == C.EXPECTED["rows_2020"]
    assert d["participant"].is_unique and d["person_id"].is_unique, "duplicate participant"
    assert not set(d.loc[d["split"] == "train", "participant"]) & set(d.loc[d["split"] == "test", "participant"])
    assert (d["pooled_weight"] > 0).all()

    # diagnosis timing (raw ages: the clean age equals AGEP_A wherever it is known)
    ok = d["age"].notna()
    assert (d.loc[ok, "age"] == d.loc[ok, "AGEP_A"]).all()
    d["years_since_dx"], d["dx_group"] = diagnosis_group(y, d["AGEP_A"], d["LUNGAGETC_A"])
    d["age_at_diagnosis"] = d["LUNGAGETC_A"].where((y == 1) & d["LUNGAGETC_A"].between(0, 85))
    d["dx_topcoded"] = (y == 1) & ((d["AGEP_A"] == 85) | (d["LUNGAGETC_A"] == 85))
    d["n_cancers"] = d["NUMCAN_A"].where(d["NUMCAN_A"].between(1, 10))

    # answers -> the inference schema's categories (missing -> "Unknown")
    for c in TEXT:
        d[c] = d[c].fillna("Unknown")
    for c in BINARY:
        d[c] = d[c].map({1.0: "Yes", 0.0: "No"}).fillna("Unknown")
    for c, allowed in C.CATEGORIES.items():
        bad = set(d[c]) - set(allowed)
        assert not bad, f"{c}: values outside the schema {bad}"
    out = d[META + ["age"] + list(C.CATEGORIES)]
    if write:
        C.PROCESSED.mkdir(parents=True, exist_ok=True)
        out.to_csv(C.COHORT_FILE, index=False)
        (C.PROCESSED / "cohort_summary.json").write_text(json.dumps(cohort_summary(out), indent=2))
    return out


def cohort_summary(d):
    """Counts reported in the documentation (descriptive; the test rows only counted)."""
    s = {
        "rows": len(d),
        "cases": int(d["lung_cancer"].sum()),
        "by_split": {},
        "dx_group_all_cases": {},
        "sha256": file_sha256(C.COHORT_FILE) if C.COHORT_FILE.exists() else None,
    }
    for sp, g in d.groupby("split"):
        s["by_split"][sp] = {
            "rows": len(g),
            "cases": int(g["lung_cancer"].sum()),
            "dx_group": g["dx_group"].value_counts().to_dict(),
        }
    cases = d[d["lung_cancer"] == 1]
    s["dx_group_all_cases"] = cases["dx_group"].value_counts().to_dict()
    s["dx_topcoded_cases"] = int(cases["dx_topcoded"].sum())
    unk = cases["dx_group"] == "unknown"
    missing = cases["age_at_diagnosis"].isna() | cases["age"].isna()
    s["dx_unknown_not_ascertained"] = int((unk & missing).sum())
    s["dx_unknown_topcoded_ambiguous"] = int((unk & ~missing & cases["dx_topcoded"]).sum())
    s["dx_unknown_other"] = int((unk & ~missing & ~cases["dx_topcoded"]).sum())
    s["years_since_dx_exact_n"] = int(cases["years_since_dx"].notna().sum())
    s["years_since_dx_median"] = float(cases["years_since_dx"].median())
    s["years_since_dx_le1"] = int((cases["years_since_dx"] <= 1).sum())
    s["years_since_dx_le5"] = int((cases["years_since_dx"] <= 5).sum())
    s["cases_multiple_cancers"] = int((cases["n_cancers"] > 1).sum())
    return s


def file_sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def load_cohort(split="train", allow_test=False, cohort="all"):
    """Rows of the corrected cohort. split: 'train' (default), 'test' or 'all'. The held-out test rows are returned
    only with allow_test=True (used by final.evaluate_test, once). cohort='recent' keeps non-cases and cases
    diagnosed <= 2 years before interview (older and unknown-timing cases are EXCLUDED, never relabelled)."""
    if split != "train" and not allow_test:
        raise PermissionError(
            "the held-out test rows are reserved for the single final evaluation "
            "(final.evaluate_test); pass allow_test=True only there"
        )
    if not C.COHORT_FILE.exists():
        raise FileNotFoundError(f"{C.COHORT_FILE} not found: run `python -m lung_cancer_pipeline build-cohort`")
    d = pd.read_csv(
        C.COHORT_FILE,
        dtype={c: str for c in C.CATEGORIES},
        keep_default_na=False,
        na_values={"age": [""], "years_since_dx": [""], "age_at_diagnosis": [""], "n_cancers": [""]},
    )
    if split != "all":
        d = d[d["split"] == split]
    if cohort == "recent":
        d = d[d["dx_group"].isin(["non-case", "le2"])]
    elif cohort != "all":
        raise ValueError(cohort)
    return d.reset_index(drop=True)


def grouped_folds(y, groups, n_splits, seed):
    """Stratified folds that never split a participant (StratifiedGroupKFold, shuffled). With seed 42 and 5 splits
    on the training cohort these are exactly the E1/E2/E3 outer folds."""
    cv = StratifiedGroupKFold(n_splits, shuffle=True, random_state=seed)
    return list(cv.split(np.zeros(len(y)), y, groups))
