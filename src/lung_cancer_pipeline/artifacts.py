"""Model artifacts: <name>.skops (fitted preprocessing + model, one sklearn Pipeline) + <name>.json (manifest).

Safety: skops (scikit-learn's secure format) loads only types on an explicit allow-list, never arbitrary pickled
code; in addition the manifest's SHA-256 must match the file before anything is loaded. Load only artifacts produced
by `python -m lung_cancer_pipeline train`.
"""

import json
from pathlib import Path

import sklearn
import skops
import skops.io as sio

from .data import file_sha256

# types skops reports as needing trust for our pipelines; anything else is refused
ALLOWED_TYPES = {
    "lung_cancer_pipeline.model.derive",
    "numpy.dtype",
    "xgboost.core.Booster",
    "xgboost.sklearn.XGBClassifier",
}
# a skops file restores sklearn objects field by field: loading it under another sklearn/skops version can silently
# change behaviour, so these must equal the versions recorded in the manifest at training time
PINNED = {"scikit-learn": sklearn.__version__, "skops": skops.__version__}


def check_versions(manifest):
    """Raise ValueError unless the manifest records the installed scikit-learn and skops versions."""
    saved = manifest.get("versions", {})
    bad = [f"{k}: artifact {saved.get(k)}, installed {v}" for k, v in PINNED.items() if saved.get(k) != v]
    if bad:
        raise ValueError(
            f"artifact/environment version mismatch ({'; '.join(bad)}); install the locked "
            "environment (uv sync / requirements-api.txt) instead of loading it"
        )


def save(pipe, manifest, directory, name):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    path = directory / f"{name}.skops"
    sio.dump(pipe, path)
    untrusted = sio.get_untrusted_types(file=path)
    unexpected = set(untrusted) - ALLOWED_TYPES
    assert not unexpected, f"artifact contains types outside the allow-list: {unexpected}"
    sha = file_sha256(path)
    manifest = {
        "model_version": f"{name}@{manifest['run_version']}+{sha[:12]}",
        **manifest,
        "artifact_file": path.name,
        "artifact_sha256": sha,
        "skops_trusted_types": untrusted,
    }
    (directory / f"{name}.json").write_text(json.dumps(manifest, indent=2, default=str))
    return manifest


def load(directory, name):
    """(pipeline, manifest). Raises if the file hash differs from the manifest, a type is not allow-listed or the
    installed scikit-learn/skops versions differ from the ones the artifact was saved with."""
    directory = Path(directory)
    manifest = json.loads((directory / f"{name}.json").read_text())
    check_versions(manifest)
    path = directory / manifest["artifact_file"]
    sha = file_sha256(path)
    if sha != manifest["artifact_sha256"]:
        raise ValueError(f"{path}: SHA-256 {sha} does not match the manifest; refusing to load")
    untrusted = sio.get_untrusted_types(file=path)
    unexpected = set(untrusted) - ALLOWED_TYPES
    if unexpected:
        raise ValueError(f"{path}: types outside the allow-list {sorted(unexpected)}; refusing to load")
    return sio.load(path, trusted=untrusted), manifest
