"""Target, cohort and fold construction."""

import numpy as np
import pandas as pd
import pytest
from conftest import requires_data

from lung_cancer_pipeline import config as C
from lung_cancer_pipeline import data


def test_target_from_codes():
    canev = [1, 1, 1, 2, 7, 1, 9]
    lung = [1, 2, 9, np.nan, np.nan, 7, 1]
    t = data.target_from_codes(canev, lung)
    assert t[0] == 1 and t[1] == 0 and t[3] == 0  # lung cancer / other cancer / never any cancer
    assert np.isnan(t[2]) and np.isnan(t[4]) and np.isnan(t[5]) and np.isnan(t[6])  # unknown answers -> removed


@pytest.mark.parametrize(
    "y, age, dx, group, years",
    [
        (1, 70, 69, "le2", 1),
        (1, 70, 68, "le2", 2),
        (1, 70, 67, "gt2", 3),
        (1, 85, 80, "gt2", np.nan),  # 85+ at interview: 85 - 80 = 5 is a lower bound, certainly > 2
        (1, 85, 84, "unknown", np.nan),  # lower bound 1: cannot tell whether <= 2
        (1, 85, 85, "unknown", np.nan),  # both top-coded
        (1, 70, 99, "unknown", np.nan),
        (1, 97, 60, "unknown", np.nan),  # not ascertained
        (1, 60, 65, "unknown", np.nan),  # inconsistent (diagnosed after interview)
        (0, 50, np.nan, "non-case", np.nan),
    ],
)
def test_diagnosis_group(y, age, dx, group, years):
    yrs, grp = data.diagnosis_group([y], [age], [dx])
    assert grp[0] == group
    assert (np.isnan(yrs[0]) and np.isnan(years)) or yrs[0] == years


def test_grouped_folds_keep_participants_together():
    rng = np.random.default_rng(1)
    groups = np.repeat(np.arange(300), 3)  # every participant has 3 rows
    y = np.repeat(rng.uniform(size=300) < 0.1, 3).astype(int)
    folds = data.grouped_folds(y, groups, 5, 42)
    fold_of = np.full(len(y), -1)
    for k, (tr, va) in enumerate(folds):
        assert not set(groups[tr]) & set(groups[va])
        assert (fold_of[va] == -1).all()
        fold_of[va] = k
    assert (fold_of >= 0).all()
    assert pd.Series(fold_of).groupby(groups).nunique().eq(1).all()
    assert data.grouped_folds(y, groups, 5, 42)[0][1].tolist() == folds[0][1].tolist()  # reproducible


def test_test_rows_need_explicit_permission():
    with pytest.raises(PermissionError):
        data.load_cohort("test")
    with pytest.raises(PermissionError):
        data.load_cohort("all")


# ---------------------------------------------------------------- real data
@requires_data
def test_cohort_counts_and_integrity():
    d = data.load_cohort("all", allow_test=True)
    for part in ("train", "test"):
        g = d[d["split"] == part]
        assert (len(g), int(g["lung_cancer"].sum())) == C.EXPECTED[part]
    assert (len(d), int(d["lung_cancer"].sum())) == C.EXPECTED["all"]
    assert (d["year"] == 2020).sum() == C.EXPECTED["rows_2020"]  # re-interviews removed
    assert d["participant"].is_unique and d["person_id"].is_unique
    tr, te = set(d.loc[d["split"] == "train", "participant"]), set(d.loc[d["split"] == "test", "participant"])
    assert not tr & te
    for f, allowed in C.CATEGORIES.items():
        assert set(d[f]) <= set(allowed), f
    assert (d["pooled_weight"] > 0).all()


@requires_data
def test_recent_diagnosis_cohort():
    d = data.load_cohort("all", allow_test=True)
    cases = d[d["lung_cancer"] == 1]
    assert cases["dx_group"].value_counts().to_dict() == {"gt2": 321, "le2": 219, "unknown": 30}
    r = data.load_cohort("train", cohort="recent")
    assert int(r["lung_cancer"].sum()) == 179 and len(r) == 111106 + 179
    assert set(r.loc[r["lung_cancer"] == 1, "dx_group"]) == {"le2"}  # older / unknown cases excluded, not relabelled
    assert (r["lung_cancer"] == 0).sum() == (data.load_cohort()["lung_cancer"] == 0).sum()


@requires_data
def test_folds_reproduce_historical_e1_folds():
    oof = C.ROOT / "results" / "modelling" / "oof_predictions.csv.gz"
    if not oof.exists():
        pytest.skip("historical E1 predictions not present")
    d = data.load_cohort()
    f = data.grouped_folds(d["lung_cancer"].to_numpy(), d["participant"].to_numpy(), 5, 42)
    fold_of = np.empty(len(d), int)
    for k, (_, va) in enumerate(f):
        fold_of[va] = k
    e1 = pd.read_csv(oof, usecols=["person_id", "fold"])
    assert (e1["person_id"] == d["person_id"]).all() and (e1["fold"].to_numpy() == fold_of).all()
