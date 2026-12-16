"""scripts/verify_report_numbers.py on SYNTHETIC evidence files (no NHIS data, no real predictions)."""

import json

import numpy as np
import pandas as pd
import pytest

from scripts import verify_report_numbers as V


@pytest.fixture
def root(tmp_path):
    rng = np.random.default_rng(3)
    n = 3000
    y = (np.arange(n) % 20 == 0).astype(int)  # 5% cases, spread over every fold

    def score():
        return np.clip(0.03 + 0.05 * y + rng.normal(0, 0.03, n), 1e-4, 1 - 1e-4)

    res = tmp_path / "results" / "final_v1"
    (res / "test").mkdir(parents=True)
    (res / "cv").mkdir()
    pd.DataFrame(
        {
            "person_id": [f"SYNTH_{i}" for i in range(n)],
            "y": y,
            "dx_group": np.where(y == 1, rng.choice(["le2", "gt2"], n), "non-case"),
            "proxy": rng.integers(0, 2, n),
            "lr_reduced": score(),
            "lr_full": score(),
            "xgb_reduced": score(),
        }
    ).to_csv(res / "test" / "test_predictions.csv.gz", index=False)
    oof = {"y": y}
    for r in V.REPS:
        oof[f"fold_rep{r}"] = rng.permutation(np.arange(n) % 5)
        oof[f"logreg_reduced_rep{r}"], oof[f"logreg_full_rep{r}"] = score(), score()
    pd.DataFrame(oof).to_csv(res / "cv" / "oof_all.csv.gz", index=False)
    for rel, content in {
        "data/processed/cohort_summary.json": json.dumps({"rows": n}),
        "models/final_v1/lr_reduced.json": json.dumps(
            {"operating_point": "recall_0.60", "thresholds": {"recall_0.60": 0.05}}
        ),
        "docs/report/generated/numbers.tex": "",
    }.items():
        (tmp_path / rel).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / rel).write_text(content)
    return tmp_path


def write_report(root, checks, override=None):
    """numbers.tex in the report's macro format, holding the given values (thousands separator as LaTeX's {,})."""
    values = {key: got for _, key, _, got, _ in checks} | (override or {})
    (root / "docs/report/generated/numbers.tex").write_text(
        "".join(f"\\expandafter\\def\\csname r@{k}\\endcsname{{{v.replace(',', '{,}')}}}\n" for k, v in values.items())
    )


def test_matching_report_passes_and_a_changed_number_fails(root):
    before = {p: p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file()}
    first = V.checks(root)
    assert len(first) == 14 and not any(ok for *_, ok in first)  # empty report: nothing matches
    write_report(root, first)
    assert V.main(root) == 0
    write_report(root, first, {"test-lr-reduced-all-ap": "0.9999"})
    result = V.checks(root)
    assert [name for name, *_, ok in result if not ok] == ["test AP, primary"]
    assert V.main(root) == 1
    after = {p: p.stat().st_mtime_ns for p in root.rglob("*") if p.is_file() and p.suffix != ".tex"}
    assert after == {p: t for p, t in before.items() if p.suffix != ".tex"}  # read-only on the evidence


def test_missing_input_names_its_source(root):
    (root / "results/final_v1/cv/oof_all.csv.gz").unlink()
    with pytest.raises(SystemExit) as e:
        V.checks(root)
    assert "MISSING CV out-of-fold predictions" in e.value.code and "lung_cancer_pipeline cv" in e.value.code


def test_schema_is_checked(root):
    p = root / "results/final_v1/test/test_predictions.csv.gz"
    pd.read_csv(p).drop(columns="lr_full").to_csv(p, index=False)
    with pytest.raises(SystemExit) as e:
        V.checks(root)
    assert "SCHEMA test predictions" in e.value.code and "lr_full" in e.value.code


def test_provenance_against_committed_hashes(root):
    key = "results/final_v1/test/test_predictions.csv.gz"
    assert dict(V.provenance(root))[key] is None  # no hash file
    ref = root / "results/final_v1/verification/evidence_sha256.json"
    ref.parent.mkdir(parents=True)
    ref.write_text(json.dumps({key: V.content_sha256(root / key)}))
    assert dict(V.provenance(root))[key] is True
    ref.write_text(json.dumps({key: "0" * 64}))
    assert dict(V.provenance(root))[key] is False
