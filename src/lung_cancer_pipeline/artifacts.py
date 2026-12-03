"""Model artifacts: <name>.skops (fitted preprocessing + model, one sklearn Pipeline) + <name>.json (manifest).

Safety: skops (scikit-learn's secure format) loads only types on an explicit allow-list, never arbitrary pickled
code; in addition the manifest's SHA-256 must match the file before anything is loaded. Load only artifacts produced
by `python -m lung_cancer_pipeline train`.
"""
import json
from pathlib import Path

import skops.io as sio

from .data import file_sha256

# types skops reports as needing trust for our pipelines; anything else is refused
ALLOWED_TYPES = {"lung_cancer_pipeline.model.derive", "numpy.dtype",
                 "xgboost.core.Booster", "xgboost.sklearn.XGBClassifier"}


def save(pipe, manifest, directory, name):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.skops"
    sio.dump(pipe, path)
    untrusted = sio.get_untrusted_types(file=path)
    unexpected = set(untrusted) - ALLOWED_TYPES
    assert not unexpected, f"artifact contains types outside the allow-list: {unexpected}"
    sha = file_sha256(path)
    manifest = {"model_version": f"{name}@{manifest['run_version']}+{sha[:12]}", **manifest,
                "artifact_file": path.name, "artifact_sha256": sha, "skops_trusted_types": untrusted}
    (directory / f"{name}.json").write_text(json.dumps(manifest, indent=2, default=str))
    return manifest


def load(directory, name):
    """(pipeline, manifest). Raises if the file hash differs from the manifest or a type is not allow-listed."""
    directory = Path(directory)
    manifest = json.loads((directory / f"{name}.json").read_text())
    path = directory / manifest["artifact_file"]
    sha = file_sha256(path)
    if sha != manifest["artifact_sha256"]:
        raise ValueError(f"{path}: SHA-256 {sha} does not match the manifest; refusing to load")
    untrusted = sio.get_untrusted_types(file=path)
    unexpected = set(untrusted) - ALLOWED_TYPES
    if unexpected:
        raise ValueError(f"{path}: types outside the allow-list {sorted(unexpected)}; refusing to load")
    return sio.load(path, trusted=untrusted), manifest
