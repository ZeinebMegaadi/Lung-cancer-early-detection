"""Consistency checks for the results registry (scripts/build_results_registry.py) and the documents that quote it.

The registry is derived evidence: these tests fail if a source file changed after the registry was built, if a
registry value no longer matches a fresh read of its source, if the report, API or website quote a different
number, or if a known-wrong historical statement reappears in a current document.
"""

import json
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
REG_FILE = ROOT / "results" / "registry" / "verified_results.json"
pytestmark = pytest.mark.skipif(not REG_FILE.exists(), reason="results registry not built")


@pytest.fixture(scope="module")
def reg():
    return json.loads(REG_FILE.read_text())


def _ignored(rel):
    return subprocess.run(["git", "check-ignore", "-q", rel], cwd=ROOT).returncode == 0


def _rebuilt_outputs(reg):
    """Git-ignored build outputs regenerated since the registry was built (CI rebuilds the cohort from the public NHIS
    files). build-cohort gzips cohort.csv.gz with the build time in the gzip header, so the cohort file's SHA-256 in
    cohort_summary.json changes on every build even when the rows are identical; every other value must still match."""
    import scripts.build_results_registry as B

    return {
        rel
        for rel, sha in reg["sources"].items()
        if (ROOT / rel).exists() and _ignored(rel) and not B.same_content(rel, sha)
    }


def test_every_source_still_has_the_hash_recorded_in_the_registry(reg):
    import scripts.build_results_registry as B

    checked = 0
    rebuilt = _rebuilt_outputs(reg)
    for rel, sha in reg["sources"].items():
        p = ROOT / rel
        if not p.exists():
            assert _ignored(rel), f"tracked registry source missing: {rel}"
            continue  # git-ignored local build output (e.g. data/processed/cohort_summary.json) not present here
        if rel in rebuilt:
            continue  # regenerated build output: its values are compared in the next test
        assert B.same_content(rel, sha), f"{rel} changed after the registry was built"
        checked += 1
    assert checked >= len(reg["sources"]) - 1


def test_registry_values_equal_a_fresh_read_of_the_sources(reg):
    if not all((ROOT / rel).exists() for rel in reg["sources"]):
        pytest.skip("a git-ignored source is not present")
    import scripts.build_results_registry as B

    rebuilt = _rebuilt_outputs(reg)
    B.SOURCES.clear()
    B.VALUES.clear()
    B.build()
    fresh = {k: v["value"] for k, v in B.VALUES.items()}
    stored = {k: v["value"] for k, v in reg["values"].items()}
    assert fresh.keys() == stored.keys()
    for k in fresh:
        if reg["values"][k]["source"] in rebuilt and reg["values"][k]["selector"] == "sha256":
            continue  # the gzip file's hash includes its build time (see _rebuilt_outputs)
        assert fresh[k] == pytest.approx(stored[k]) if isinstance(fresh[k], float) else fresh[k] == stored[k], k
    assert B.master_table().to_dict(orient="records") == reg["experiments"]


def test_rebuild_refuses_a_changed_source_unless_accepted(reg, tmp_path, monkeypatch):
    if not all((ROOT / rel).exists() for rel in reg["sources"]):
        pytest.skip("a git-ignored source is not present")
    import scripts.build_results_registry as B

    tampered = json.loads(json.dumps(reg))
    first = next(iter(tampered["sources"]))
    tampered["sources"][first] = "0" * 64  # pretend the file had another hash when the registry was built
    (tmp_path / "verified_results.json").write_text(json.dumps(tampered))
    monkeypatch.setattr(B, "OUT", tmp_path)  # never touches results/registry/
    for argv, refused in ((["build"], True), (["build", "--accept-changed-sources"], False)):
        B.SOURCES.clear()
        B.VALUES.clear()
        monkeypatch.setattr("sys.argv", argv)
        if refused:
            with pytest.raises(SystemExit, match=re.escape(first)):
                B.main()
        else:
            B.main()
            assert json.loads((tmp_path / "verified_results.json").read_text())["sources"][first] != "0" * 64


def test_every_value_names_a_registered_source(reg):
    for k, v in reg["values"].items():
        assert v["source"] in reg["sources"], k
        assert v["selector"] and v["description"], k


def test_registry_agrees_with_the_frozen_manifest_and_history(reg):
    v = {k: x["value"] for k, x in reg["values"].items()}
    man = json.loads((ROOT / "models" / "final_v1" / "lr_reduced.json").read_text())
    assert v["final_v1.threshold"] == man["thresholds"]["recall_0.60"]
    assert v["final_v1.model_version"] == man["model_version"]
    assert v["final_v1.artifact_sha256"] == man["artifact_sha256"]
    assert v["cohort.train.rows"] == man["training_data"]["rows"] == v["e1.training_rows"]
    assert v["e1.variants"] == 15 and v["e1.rows_total"] == 17
    assert round(v["e1.ap_min"], 3) == 0.029 and round(v["e1.ap_max"], 3) == 0.051
    for run in ("rare_event_v1", "experimental_v2", "experimental_v3", "experimental_v4", "subgroup_uncertainty_v1"):
        p = ROOT / "results" / run / "run.json"
        if p.exists():
            assert json.loads(p.read_text())["test_rows_used"] == 0, run


def test_report_numbers_match_the_registry(reg):
    nums = ROOT / "docs" / "report" / "generated" / "numbers.tex"
    if not nums.exists():
        pytest.skip("report numbers not generated")
    R = dict(re.findall(r"\\csname r@([^\\]+)\\endcsname\{(.*)\}", nums.read_text()))
    v = {k: x["value"] for k, x in reg["values"].items()}
    assert R["thrPrimary"] == f"{v['final_v1.threshold']:.5f}"
    assert R["test-lr-reduced-all-ap"] == f"{v['test.lr_reduced.ap']:.4f}"
    assert R["all-logreg-reduced-ap-mean"] == f"{v['cv.logreg_reduced.ap_mean']:.4f}"
    assert R["reg-income-high-recall"] == f"{v['income.high.recall']:.2f}"
    assert R["reg-e1-variants"] == str(v["e1.variants"])


def test_api_limitations_quote_registry_values(api_client, reg):
    v = {k: x["value"] for k, x in reg["values"].items()}
    lim = " ".join(api_client.get("/api/project").json()["limitations_post_freeze"])
    assert f"{v['ageband.18_49.oe']:.2f} at ages 18-49" in lim
    assert f"({v['income.high.recall']:.2f}, 95%" in lim
    assert f"{v['never_smokers.tp']} of {v['never_smokers.cases']} never-smoking" in lim
    assert "does not rule out" in lim and "not a fairness assessment" in lim
    r = api_client.get("/api/results")
    assert r.status_code == 200 and len(r.json()["experiments"]) == len(reg["experiments"])


# Statements found wrong by the audits. Audit logs, changelogs and archived editions may quote them; current documents
# may not. Each pattern is matched case-insensitively.
DENYLIST = {
    r"0\.045\s*[-–]+\s*0\.051": "E1 AP range is 0.029-0.051 across 15 model variants",
    r"\b16 (model )?variants": "E1 has 15 model variants (+ 2 baselines)",
    r"caused\s+by\s+the\s+linear\s+age": "age-band miscalibration cause is not established",
    r"narrowly\s+passing\s+the\s+selection\s+policy": "regional gain: post hoc policy, interval includes 0, not adopted",
    r"added\s+nothing\s+measurable": "regional variables added +0.0012 AP, interval includes 0",
    r"splines? did not change": "splines moved the band ratios partly without improving log-loss",
    r"not\s+a\s+(small-sample|sample-size)\s+artefact|not\s+sample-size\s+driven": "repeated CV re-uses the same cases; "
    "the interval, not the repetitions, carries the sample-size uncertainty",
}
CURRENT_DOCS = [
    "README.md", "docs/model_card.md", "docs/DEMO_GUIDE.md", "docs/PLATFORM_GUIDE.md", "docs/methodology.md",
    "docs/RARE_EVENT_REPORT.md", "docs/REPRODUCIBILITY.md", "docs/FINAL_IMPLEMENTATION_AUDIT.md",
    "docs/API_REFERENCE.md", "docs/FRONTEND_HANDOFF.md", "docs/DEVELOPER_HANDOFF.md", "docs/DOCKER_DEPLOYMENT.md",
    "docs/REPRODUCIBILITY_GUIDE.md", "docs/STATISTICAL_LIMITATIONS_AND_SURVEY_DESIGN.md",
    "api/main.py", "web/app.js", "web/index.html", *[f"docs/report/sections/{p.name}" for p in (ROOT / "docs/report/sections").glob("*.tex")],
]  # fmt: skip


@pytest.mark.parametrize("rel", CURRENT_DOCS)
def test_current_documents_do_not_repeat_corrected_statements(rel):
    p = ROOT / rel
    if not p.exists():
        pytest.skip(f"{rel} not present")
    text = p.read_text(encoding="utf-8", errors="replace")
    if rel.endswith("appendix.tex"):  # the corrections appendix quotes the old statements to correct them
        text = text.split(r"\section{Feature definitions}", 1)[-1]
    for pat, why in DENYLIST.items():
        m = re.search(pat, text, flags=re.I)
        assert m is None, f"{rel}: '{m.group(0)}' ({why})"
