"""How much uncertainty do the post-freeze subgroup findings carry once the survey design is respected?

Training rows only; final_v1's saved out-of-fold predictions (repetition 0) and its frozen threshold; nothing is
fitted. For each headline subgroup statistic it reports:
  - the interval used in the report (Wilson / Newcombe / exact Poisson: rows treated as independent);
  - a Bonferroni-adjusted Newcombe interval for the income comparison (the 'High' group was singled out after looking
    at all four one-vs-rest comparisons);
  - a stratified PSU-cluster bootstrap interval (PSUs resampled within PSTRAT, as for the held-out test evidence),
    unweighted, and the ratio of its width to the independent-rows width (an approximate design effect on the SE);
  - the survey-weighted point estimate with its own PSU-cluster bootstrap interval (sensitivity, not a population
    estimate: the probabilities are on the unweighted sample scale).
All intervals hold the out-of-fold predictions fixed: they do not include the variability of refitting the model.

    python scripts/subgroup_uncertainty.py      -> results/subgroup_uncertainty_v1/
"""

import json
import sys
from pathlib import Path
from time import perf_counter

import numpy as np
import pandas as pd
from scipy.stats import norm

sys.path.insert(0, str(Path(__file__).resolve().parent))
from experimental_v2 import BANDS, LABELS, oe_row  # noqa: E402
from experimental_v4 import band_of, newcombe  # noqa: E402
from rare_event_study import wilson  # noqa: E402

from lung_cancer_pipeline import config as C  # noqa: E402
from lung_cancer_pipeline import data, metrics  # noqa: E402

OUT = C.ROOT / "results" / "subgroup_uncertainty_v1"
REGISTRY = C.ROOT / "results" / "registry" / "verified_results.json"
INCOME = ["Below poverty", "Low", "Middle", "High"]


def main():
    t0 = perf_counter()
    d = data.load_cohort("train")
    assert (d["split"] == "train").all()
    oof = pd.read_csv(C.RESULTS / "cv" / "oof_all.csv.gz")
    assert (oof["person_id"].to_numpy() == d["person_id"].to_numpy()).all(), "OOF file and cohort out of order"
    thr = json.loads((C.MODELS / "lr_reduced.json").read_text())["thresholds"]["recall_0.60"]
    reg = {k: v["value"] for k, v in json.loads(REGISTRY.read_text())["values"].items()}

    y = d["lung_cancer"].to_numpy()
    p = oof["logreg_reduced_rep0"].to_numpy()
    flag = p >= thr
    w = d["pooled_weight"].to_numpy()
    strata, psu = d["pstrat"].to_numpy(), d["psu"].to_numpy()
    inc = d["income_group"].to_numpy()
    never = d["smoking_status"].eq("Never").to_numpy()
    band, _ = band_of(d["age"], BANDS)
    band = np.asarray(band, dtype=object)

    # ------------------------------------------------------------------ 1. recount the headline numbers
    checks = []

    def check(name, value, expected, tol=1e-9):
        checks.append({"quantity": name, "recomputed": value, "registry_or_brief": expected,
                       "match": bool(abs(value - expected) <= tol)})  # fmt: skip

    for level, key in zip(INCOME, ["below_poverty", "low", "middle", "high"], strict=True):
        m = (inc == level) & (y == 1)
        check(f"income {level}: cases", int(m.sum()), reg[f"income.{key}.cases"])
        check(f"income {level}: recall (rep 0)", flag[m].mean(), reg[f"income.{key}.recall"])
    check("never-smoking cases", int((never & (y == 1)).sum()), reg["never_smokers.cases"])
    check("never-smoking cases flagged (rep 0)", int((flag & never & (y == 1)).sum()), reg["never_smokers.tp"])
    for lab in LABELS:
        m = band == lab
        check(f"age {lab}: cases", int(y[m].sum()), reg[f"ageband.{lab.replace('-', '_')}.cases"])
        oe5 = np.mean([y[m].sum() / oof[f"logreg_reduced_rep{r}"].to_numpy()[m].sum() for r in range(5)])
        check(f"age {lab}: O/E (mean of 5 repetitions)", oe5, reg[f"ageband.{lab.replace('-', '_')}.oe"], 1e-9)
    race_cases = d[y == 1]["race_ethnicity"].value_counts()
    check("race/ethnicity groups with < 20 cases", int((race_cases < 20).sum()), reg["race.groups_under_20_cases"])
    # fold membership: every training row is in exactly one validation fold per repetition
    for r in range(5):
        f = oof[f"fold_rep{r}"].to_numpy()
        assert set(np.unique(f)) == set(range(5)), f"rep {r}: fold ids"
    hi_case = (inc == "High") & (y == 1)
    per_fold = pd.Series(oof["fold_rep0"].to_numpy()[hi_case]).value_counts().sort_index()
    checks.append({"quantity": "high-income cases per validation fold (rep 0)", "recomputed": per_fold.tolist(),
                   "registry_or_brief": "about 24", "match": bool(per_fold.between(15, 35).all())})  # fmt: skip

    # ------------------------------------------------------------------ 2. intervals under three assumptions
    def boot(stat):
        return metrics.bootstrap(y, stat, C.BOOTSTRAP, C.SEED, strata=strata, clusters=psu)

    def recall(idx, mask, wt=False):
        mm = mask[idx] & (y[idx] == 1)
        if not mm.any():
            return np.nan
        ww = w[idx][mm] if wt else np.ones(mm.sum())
        return float((ww * flag[idx][mm]).sum() / ww.sum())

    def oe(idx, mask, wt=False):
        mm = mask[idx]
        ww = w[idx][mm] if wt else np.ones(mm.sum())
        return float((ww * y[idx][mm]).sum() / (ww * p[idx][mm]).sum())

    hi, oth = inc == "High", np.isin(inc, INCOME[:3])
    allrows = np.arange(len(y))
    stats = {
        "recall, high income": lambda i, wt=False: recall(i, hi, wt),
        "recall, other income groups": lambda i, wt=False: recall(i, oth, wt),
        "recall difference, high minus others": lambda i, wt=False: recall(i, hi, wt) - recall(i, oth, wt),
        "recall, never-smoking cases": lambda i, wt=False: recall(i, never, wt),
        "O/E, age 18-49": lambda i, wt=False: oe(i, band == "18-49", wt),
        "O/E, age 65-74": lambda i, wt=False: oe(i, band == "65-74", wt),
    }
    k_hi, n_hi = int(flag[hi & (y == 1)].sum()), int((hi & (y == 1)).sum())
    k_ot, n_ot = int(flag[oth & (y == 1)].sum()), int((oth & (y == 1)).sum())
    k_nv, n_nv = int(flag[never & (y == 1)].sum()), int((never & (y == 1)).sum())
    z_bonf = norm.ppf(1 - 0.05 / (2 * 4))  # four one-vs-rest income comparisons were looked at

    def bonf_newcombe():
        p1, p2 = k_hi / n_hi, k_ot / n_ot
        l1, u1 = wilson(k_hi, n_hi, z_bonf)
        l2, u2 = wilson(k_ot, n_ot, z_bonf)
        dl = p1 - p2
        return dl - np.sqrt((p1 - l1) ** 2 + (u2 - p2) ** 2), dl + np.sqrt((u1 - p1) ** 2 + (p2 - l2) ** 2)

    independent = {
        "recall, high income": ("Wilson", wilson(k_hi, n_hi)),
        "recall, other income groups": ("Wilson", wilson(k_ot, n_ot)),
        "recall difference, high minus others": ("Newcombe", newcombe(k_hi, n_hi, k_ot, n_ot)[1:]),
        "recall, never-smoking cases": ("Wilson", wilson(k_nv, n_nv)),
        "O/E, age 18-49": ("exact Poisson", (oe_row(y[band == "18-49"], p[band == "18-49"])["oe_lo"],
                                             oe_row(y[band == "18-49"], p[band == "18-49"])["oe_hi"])),
        "O/E, age 65-74": ("exact Poisson", (oe_row(y[band == "65-74"], p[band == "65-74"])["oe_lo"],
                                             oe_row(y[band == "65-74"], p[band == "65-74"])["oe_hi"])),
    }  # fmt: skip
    rows = []
    for name, fn in stats.items():
        method, (ilo, ihi) = independent[name]
        blo, bhi = boot(fn)
        wlo, whi = boot(lambda i, f=fn: f(i, True))
        rows.append({"statistic": name, "estimate": fn(allrows), "independent_method": method,
                     "independent_lo": ilo, "independent_hi": ihi,
                     "psu_boot_lo": blo, "psu_boot_hi": bhi, "width_ratio_psu_vs_independent": (bhi - blo) / (ihi - ilo),
                     "weighted_estimate": fn(allrows, True), "weighted_psu_boot_lo": wlo, "weighted_psu_boot_hi": whi})  # fmt: skip
    table = pd.DataFrame(rows)
    blo, bhi = bonf_newcombe()
    table.loc[table["statistic"].str.startswith("recall difference"), ["bonferroni_newcombe_lo", "bonferroni_newcombe_hi"]] = [blo, bhi]  # fmt: skip

    # ------------------------------------------------------------------ 3. how independent are the 25 'replicates'?
    reps = []
    for r in range(5):
        pr = oof[f"logreg_reduced_rep{r}"].to_numpy() >= thr
        reps.append({"rep": r, "recall_high": pr[hi & (y == 1)].mean(), "recall_others": pr[oth & (y == 1)].mean()})
    reps = pd.DataFrame(reps)
    reps["difference"] = reps["recall_high"] - reps["recall_others"]
    flags = np.column_stack([oof[f"logreg_reduced_rep{r}"].to_numpy()[hi & (y == 1)] >= thr for r in range(5)])
    agree = float((flags == flags[:, :1]).all(axis=1).mean())  # share of high-income cases with the same flag in all 5

    OUT.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(checks).to_csv(OUT / "recount_checks.csv", index=False)
    table.to_csv(OUT / "subgroup_intervals.csv", index=False)
    reps.to_csv(OUT / "income_gap_by_repetition.csv", index=False)
    run = {
        "created": pd.Timestamp.now("UTC").isoformat(timespec="seconds"),
        "script": "scripts/subgroup_uncertainty.py",
        "training_rows": len(d), "training_cases": int(y.sum()), "test_rows_used": 0, "fitted_models": 0,
        "predictions": "results/final_v1/cv/oof_all.csv.gz, logreg_reduced_rep0 (repetition 0)",
        "frozen_threshold": thr, "bootstrap": {"resamples": C.BOOTSTRAP, "seed": C.SEED,
                                               "unit": "PSU (pstrat_ppsu) within PSTRAT, all rows of a drawn PSU kept"},
        "psus": int(pd.Series(psu).nunique()), "strata": int(pd.Series(strata).nunique()),
        "bonferroni": f"4 one-vs-rest income comparisons; z = {z_bonf:.4f} (98.75% two-sided)",
        "high_income_cases_same_flag_in_all_5_repetitions": agree,
        "recount_all_match": bool(all(c["match"] for c in checks)),
        "wall_s": round(perf_counter() - t0, 1),
        "status": "post hoc uncertainty check of reported numbers; no model fitted; final_v1 unchanged",
    }  # fmt: skip
    (OUT / "run.json").write_text(json.dumps(run, indent=2))
    pd.set_option("display.width", 250)
    print(pd.DataFrame(checks).to_string())
    print(table.round(3).to_string())
    print(reps.round(3).to_string())
    print(json.dumps(run, indent=2))
    assert run["recount_all_match"], "a reported number does not match its recount"


if __name__ == "__main__":
    main()
