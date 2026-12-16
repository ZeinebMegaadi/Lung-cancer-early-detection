"""Independent check that the report's headline numbers match the saved PREDICTIONS (not the summary CSVs).

    python scripts/verify_report_numbers.py            exit 0 = every number matches, 1 = mismatch, 2 = inputs missing

Read-only: it recomputes metrics from the evidence files and compares them, formatted as the report formats them,
with docs/report/generated/numbers.tex. It never fits, predicts or evaluates anything and writes no file.

Inputs (see docs/REPRODUCIBILITY.md section 4):
  committed     docs/report/generated/numbers.tex, models/final_v1/lr_reduced.json,
                results/final_v1/verification/evidence_sha256.json (content hashes of the original evidence files)
  not in Git    results/final_v1/test/test_predictions.csv.gz   participant-level; obtain the original from the team
                results/final_v1/cv/oof_all.csv.gz               participant-level; or regenerate with `cv` (training rows)
                data/processed/cohort_summary.json               regenerate with `build-cohort`
"""

import gzip
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score as ap
from sklearn.metrics import roc_auc_score as auc

ROOT = Path(__file__).resolve().parents[1]
REPS = range(5)


def inputs(root):
    """name -> (path, required columns or None, where the file comes from)."""
    res = root / "results" / "final_v1"
    return {
        "test predictions": (
            res / "test" / "test_predictions.csv.gz",
            {"y", "lr_reduced", "lr_full", "xgb_reduced", "dx_group", "proxy"},
            "written once by `python -m lung_cancer_pipeline evaluate-test` (2026-12-03). Not in Git "
            "(participant-level): get the original file from the project team. NEVER re-run "
            "evaluate-test to recreate it.",
        ),
        "CV out-of-fold predictions": (
            res / "cv" / "oof_all.csv.gz",
            {"y"} | {f"{c}{r}" for c in ("fold_rep", "logreg_reduced_rep", "logreg_full_rep") for r in REPS},
            "written by `python -m lung_cancer_pipeline cv` (training rows only; about "
            "6 min on 20 cores). Not in Git (participant-level).",
        ),
        "cohort summary": (
            root / "data" / "processed" / "cohort_summary.json",
            None,
            "written by `python -m lung_cancer_pipeline build-cohort` (needs data/raw/nhis).",
        ),
        "report numbers": (root / "docs" / "report" / "generated" / "numbers.tex", None, "committed"),
        "primary manifest": (root / "models" / "final_v1" / "lr_reduced.json", None, "committed"),
    }


def content_sha256(path):
    """SHA-256 of the decompressed content (a gzip header stores a timestamp, the data does not)."""
    with gzip.open(path) if path.suffix == ".gz" else open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def load(root):
    """Check presence and schema of every input; raise SystemExit(2) with the source of anything missing."""
    problems, frames = [], {}
    for name, (path, cols, source) in inputs(root).items():
        if not path.is_file():
            problems.append(f"MISSING {name}: {path.relative_to(root)}\n    source: {source}")
        elif cols:
            have = set(pd.read_csv(path, nrows=0).columns)
            if cols - have:
                problems.append(f"SCHEMA {name}: {path.relative_to(root)} lacks columns {sorted(cols - have)}")
            else:
                frames[name] = pd.read_csv(path)
    if problems:
        raise SystemExit("Cannot verify; nothing was compared.\n" + "\n".join(problems))
    return frames


def provenance(root):
    """(file, matches the committed evidence hash?) for the participant-level files."""
    ref_file = root / "results" / "final_v1" / "verification" / "evidence_sha256.json"
    ref = json.loads(ref_file.read_text()) if ref_file.is_file() else {}
    out = []
    for name in ("test predictions", "CV out-of-fold predictions"):
        path = inputs(root)[name][0]
        key = path.relative_to(root).as_posix()
        out.append((key, ref.get(key) == content_sha256(path) if key in ref else None))
    return out


def checks(root):
    """[(description, macro key, value in the report, recomputed value, match)]."""
    f = load(root)
    pat = re.compile(r"csname r@(.+?)\\endcsname\{(.*)\}$")
    tex = (root / "docs" / "report" / "generated" / "numbers.tex").read_text(encoding="utf-8")
    R = {m.group(1): m.group(2).replace("{,}", ",") for line in tex.splitlines() if (m := pat.search(line))}
    out = []

    def chk(name, key, value, fmt):
        got = fmt.format(value)
        out.append((name, key, R.get(key), got, R.get(key) == got))

    t = f["test predictions"]
    y = t["y"].to_numpy()
    chk("test AP, primary", "test-lr-reduced-all-ap", ap(y, t["lr_reduced"]), "{:.4f}")
    chk("test ROC-AUC, primary", "test-lr-reduced-all-roc-auc", auc(y, t["lr_reduced"]), "{:.3f}")
    chk("test AP, LR full", "test-lr-full-all-ap", ap(y, t["lr_full"]), "{:.4f}")
    chk("test AP, XGBoost", "test-xgb-reduced-all-ap", ap(y, t["xgb_reduced"]), "{:.4f}")
    chk("test O/E, primary", "test-lr-reduced-all-oe-ratio", y.sum() / t["lr_reduced"].sum(), "{:.3f}")
    m = t["dx_group"].isin(["non-case", "le2"]).to_numpy()
    chk("test ROC-AUC, recent subset", "test-lr-reduced-recent-le2-roc-auc", auc(y[m], t["lr_reduced"][m]), "{:.3f}")
    man = json.loads((root / "models" / "final_v1" / "lr_reduced.json").read_text())
    flag = (t["lr_reduced"] >= man["thresholds"][man["operating_point"]]).to_numpy()
    tp = (flag & (y == 1)).sum()
    chk("test recall at threshold", "testop-lr-reduced-all-recall-060-recall", tp / y.sum(), "{:.3f}")
    chk("test precision at threshold", "testop-lr-reduced-all-recall-060-precision", tp / flag.sum(), "{:.3f}")
    chk("test % flagged at threshold", "testop-lr-reduced-all-recall-060-flagged-pct", 100 * flag.mean(), "{:.1f}")
    p = t["proxy"].to_numpy() == 1
    chk("test proxy recall", "testop-uspstf-proxy-all-rule-recall", (p & (y == 1)).sum() / y.sum(), "{:.3f}")

    o = f["CV out-of-fold predictions"]

    def per_fold(score, col):
        return [
            score(o["y"][o[f"fold_rep{r}"] == k], o[f"{col}_rep{r}"][o[f"fold_rep{r}"] == k])
            for r in REPS
            for k in sorted(o[f"fold_rep{r}"].unique())
        ]

    aps = per_fold(ap, "logreg_reduced")
    chk("CV AP mean, primary", "all-logreg-reduced-ap-mean", np.mean(aps), "{:.4f}")
    chk("CV AP SD, primary", "all-logreg-reduced-ap-sd", np.std(aps, ddof=1), "{:.4f}")
    chk("CV ROC-AUC mean, full", "all-logreg-full-roc-auc-mean", np.mean(per_fold(auc, "logreg_full")), "{:.3f}")
    s = json.loads((root / "data" / "processed" / "cohort_summary.json").read_text())
    chk("cohort rows", "nAll", s["rows"], "{:,}")
    return out


def main(root=ROOT):
    result = checks(root)
    for file, same in provenance(root):
        state = {
            True: "matches the committed evidence hash",
            False: "DIFFERS from the committed evidence hash "
            "(not the original file; metrics are still recomputed from it)",
            None: "no committed hash",
        }[same]
        print(f"[INFO] {file}: {state}")
    for name, _, rep, got, ok in result:
        print(f"[{'OK' if ok else 'FAIL'}] {name}: report {rep} / recomputed {got}")
    print(f"{sum(c[-1] for c in result)}/{len(result)} match")
    return 0 if all(c[-1] for c in result) else 1


if __name__ == "__main__":
    try:
        sys.exit(main())
    except SystemExit as e:
        if isinstance(e.code, str):
            print(e.code, file=sys.stderr)
            sys.exit(2)
        raise
