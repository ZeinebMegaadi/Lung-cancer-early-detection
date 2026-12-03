"""Independent check that the report's numbers match the saved PREDICTIONS (not just the summary CSVs).

    python scripts/verify_report_numbers.py      (after docs/report/build.py)

Recomputes headline metrics from results/final_v1/test/test_predictions.csv.gz and cv/oof_all.csv.gz, formats them
as the report does, and compares with docs/report/generated/numbers.tex. Exit code 1 on any mismatch.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score as ap, roc_auc_score as auc

ROOT = Path(__file__).resolve().parents[1]
RES = ROOT / "results" / "final_v1"
pattern = re.compile(r"csname r@(.+?)\\endcsname\{(.*)\}$")
R = {m.group(1): m.group(2) for line in (ROOT / "docs/report/generated/numbers.tex").read_text(encoding="utf-8")
     .splitlines() if (m := pattern.search(line))}
checks = []


def chk(name, key, value, fmt):
    got = fmt.format(value)
    checks.append((name, R.get(key), got, R.get(key) == got))


t = pd.read_csv(RES / "test" / "test_predictions.csv.gz")
y = t["y"].to_numpy()
chk("test AP, primary", "test-lr-reduced-all-ap", ap(y, t["lr_reduced"]), "{:.4f}")
chk("test ROC-AUC, primary", "test-lr-reduced-all-roc-auc", auc(y, t["lr_reduced"]), "{:.3f}")
chk("test AP, LR full", "test-lr-full-all-ap", ap(y, t["lr_full"]), "{:.4f}")
chk("test AP, XGBoost", "test-xgb-reduced-all-ap", ap(y, t["xgb_reduced"]), "{:.4f}")
chk("test O/E, primary", "test-lr-reduced-all-oe-ratio", y.sum() / t["lr_reduced"].sum(), "{:.3f}")
m = t["dx_group"].isin(["non-case", "le2"]).to_numpy()
chk("test ROC-AUC, recent subset", "test-lr-reduced-recent-le2-roc-auc", auc(y[m], t["lr_reduced"][m]), "{:.3f}")
thr = json.loads((ROOT / "models/final_v1/lr_reduced.json").read_text())["thresholds"]["recall_0.60"]
f = (t["lr_reduced"] >= thr).to_numpy()
chk("test recall at threshold", "testop-lr-reduced-all-recall-060-recall", (f & (y == 1)).sum() / y.sum(), "{:.3f}")
chk("test precision at threshold", "testop-lr-reduced-all-recall-060-precision", (f & (y == 1)).sum() / f.sum(),
    "{:.3f}")
chk("test % flagged at threshold", "testop-lr-reduced-all-recall-060-flagged-pct", 100 * f.mean(), "{:.1f}")
p = t["proxy"].to_numpy() == 1
chk("test proxy recall", "testop-uspstf-proxy-all-rule-recall", (p & (y == 1)).sum() / y.sum(), "{:.3f}")

o = pd.read_csv(RES / "cv" / "oof_all.csv.gz")
folds = [(r, k) for r in range(5) for k in range(5)]
sel = lambda r, k: o[f"fold_rep{r}"] == k  # noqa: E731
aps = [ap(o["y"][sel(r, k)], o[f"logreg_reduced_rep{r}"][sel(r, k)]) for r, k in folds]
chk("CV AP mean, primary", "all-logreg-reduced-ap-mean", np.mean(aps), "{:.4f}")
chk("CV AP SD, primary", "all-logreg-reduced-ap-sd", np.std(aps, ddof=1), "{:.4f}")
aucs = [auc(o["y"][sel(r, k)], o[f"logreg_full_rep{r}"][sel(r, k)]) for r, k in folds]
chk("CV ROC-AUC mean, full", "all-logreg-full-roc-auc-mean", np.mean(aucs), "{:.3f}")
s = json.loads((ROOT / "data/processed/cohort_summary.json").read_text())
chk("cohort rows", "nAll", s["rows"], "{:,}")
R["nAll"] = R.get("nAll", "").replace("{,}", ",")
checks[-1] = (checks[-1][0], R["nAll"], checks[-1][2], R["nAll"] == checks[-1][2])

for name, rep, got, ok in checks:
    print(f"[{'OK' if ok else 'FAIL'}] {name}: report {rep} / recomputed {got}")
print(f"{sum(c[3] for c in checks)}/{len(checks)} match")
sys.exit(0 if all(c[3] for c in checks) else 1)
