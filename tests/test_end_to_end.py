"""End to end on SYNTHETIC data: the production stages cv.run -> final.train -> final.evaluate_test -> CLI predict.

No NHIS file is read. The stages run in a subprocess whose LCP_ROOT is a temporary directory, so every path the
package derives (cohort, results/final_v1, models/final_v1) points inside it; the real research outputs cannot be
reached. Only the run size is shrunk (fewer folds/repetitions/C values/bootstrap resamples); the code is unchanged.
"""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from conftest import example_record, make_synthetic_cohort, records_of

from lung_cancer_pipeline import config as C

SRC = Path(__file__).resolve().parents[1] / "src"

DRIVER = r"""
import json, sys
from pathlib import Path
from lung_cancer_pipeline import config as C
root = Path(sys.argv[1]).resolve()
assert C.ROOT.resolve() == root and C.RESULTS.resolve().is_relative_to(root), "not isolated"
from lung_cancer_pipeline import __main__ as cli, cv, final
C.CV.update(outer_splits=3, repeats=2, inner_splits=2, final_selection_splits=3)
C.LR_C_GRID[:] = [0.01, 0.1, 1.0]
C.BOOTSTRAP = 20
C.EXPECTED["test"] = tuple(json.loads(sys.argv[2]))
cv.ANALYSES[:] = [("all", "logreg", "reduced"), ("all", "logreg", "age_only"), ("recent", "logreg", "reduced")]
final.FINAL_MODELS[:] = [("lr_reduced", "logreg", "reduced", "primary")]
cv.run(workers=1)                       # workers=1: joblib runs in this process, so the settings above apply
final.train(workers=1)
final.evaluate_test()
try:
    final.evaluate_test()
    print("SECOND_EVALUATION_ALLOWED")
except SystemExit:
    print("SECOND_EVALUATION_REFUSED")
cli.main(["predict", sys.argv[3], "--model-dir", str(C.MODELS)])
"""


@pytest.fixture(scope="module")
def run(tmp_path_factory):
    root = tmp_path_factory.mktemp("synthetic_root")
    assert root.resolve() != C.ROOT.resolve()
    d = make_synthetic_cohort()
    cohort = root / "data" / "processed" / "cohort.csv.gz"
    cohort.parent.mkdir(parents=True)
    d.to_csv(cohort, index=False)
    request = root / "request.json"
    request.write_text(json.dumps([example_record(), example_record(age=None, smoking_status="Unknown")]))
    test = d[d["split"] == "test"]
    env = {**os.environ, "LCP_ROOT": str(root), "PYTHONPATH": str(SRC)}
    expected = json.dumps([len(test), int(test["lung_cancer"].sum())])
    p = subprocess.run(
        [sys.executable, "-c", DRIVER, str(root), expected, str(request)],
        env=env,
        capture_output=True,
        text=True,
        timeout=600,
    )
    assert p.returncode == 0, p.stderr[-3000:]
    return root, d, p.stdout


def test_stages_write_their_outputs(run):
    root, _, _ = run
    res, models = root / "results" / "final_v1", root / "models" / "final_v1"
    for f in (
        "cv/fold_metrics.csv",
        "cv/summary.csv",
        "cv/oof_all.csv.gz",
        "cv/run_config.json",
        "final/final_models.csv",
        "final/thresholds.csv",
        "test/test_metrics.csv",
        "test/test_run.json",
        "test/test_predictions.csv.gz",
    ):
        assert (res / f).is_file(), f
    assert (models / "lr_reduced.skops").is_file() and (models / "lr_reduced.json").is_file()
    assert json.loads((res / "cv" / "run_config.json").read_text())["test_rows_used"] == 0


def test_cv_and_training_never_see_test_rows(run):
    root, d, _ = run
    train_ids = set(d.loc[d["split"] == "train", "person_id"])
    oof = pd.read_csv(root / "results/final_v1/cv/oof_all.csv.gz")
    assert set(oof["person_id"]) == train_ids
    man = json.loads((root / "models/final_v1/lr_reduced.json").read_text())
    assert man["training_data"]["rows"] == len(train_ids)
    pred = pd.read_csv(root / "results/final_v1/test/test_predictions.csv.gz")
    assert not set(pred["person_id"]) & train_ids


def test_cv_metrics_are_valid(run):
    root, _, _ = run
    fm = pd.read_csv(root / "results/final_v1/cv/fold_metrics.csv")
    assert len(fm) == 3 * 2 * 3  # analyses x repeats x folds
    assert fm["roc_auc"].between(0, 1).all() and fm["ap"].between(0, 1).all()
    assert fm["cal_slope"].notna().all() and (fm["oe_ratio"] > 0).all()
    oof = pd.read_csv(root / "results/final_v1/cv/oof_all.csv.gz")
    p = oof.filter(like="logreg_reduced_rep").to_numpy()
    assert np.isfinite(p).all() and ((p > 0) & (p < 1)).all()  # every training row scored once per repetition
    assert fm.loc[fm["analysis"] == "logreg_reduced", "roc_auc"].mean() > 0.6  # the simulated signal is recovered


def test_single_test_evaluation_is_locked(run):
    _, _, out = run
    assert "SECOND_EVALUATION_REFUSED" in out and "SECOND_EVALUATION_ALLOWED" not in out


def test_saved_artifact_reproduces_test_predictions(run):
    """The serialised artifact, reloaded through the shared inference path, gives the saved test scores."""
    from lung_cancer_pipeline import predict

    root, d, _ = run
    model = predict.load(root / "models" / "final_v1")
    pred = pd.read_csv(root / "results/final_v1/test/test_predictions.csv.gz").set_index("person_id")
    test = d[d["split"] == "test"].set_index("person_id").loc[pred.index]
    via_api_path = np.array([r["probability"] for r in predict.predict(model, records_of(test))])
    assert np.allclose(via_api_path, pred["lr_reduced"], rtol=1e-7, atol=0)  # CSV keeps 8 significant digits
    m = pd.read_csv(root / "results/final_v1/test/test_metrics.csv").iloc[0]
    assert m["n"] == len(test) and m["cases"] == test["lung_cancer"].sum()


def test_cli_predict_output(run):
    _, _, out = run
    results = json.loads(out[out.index("[") :])
    assert len(results) == 2
    for r in results:
        assert 0 < r["probability"] < 1 and "not a diagnosis" in r["disclaimer"]
        assert r["model_version"].startswith("lr_reduced@final_v1+")
