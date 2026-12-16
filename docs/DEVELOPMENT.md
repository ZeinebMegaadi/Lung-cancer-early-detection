# Development

Setup and environment details: [REPRODUCIBILITY.md](REPRODUCIBILITY.md) §1. In short: install
[uv](https://docs.astral.sh/uv/), then run `uv sync --locked --all-extras`. Every command below is the same on
Windows PowerShell, Linux and macOS.

## The checks CI runs (`.github/workflows/ci.yml`)

```powershell
uv sync --locked --all-extras                       # 1. lock is current; environment as locked
uv export --frozen --no-dev --no-emit-project -o requirements-api.txt -q
uv export --frozen --all-extras --no-emit-project -o requirements.txt -q
git diff --exit-code requirements-api.txt requirements.txt   # 2. exported files match the lock
uv run ruff check .                                  # 3. lint (pyflakes, pycodestyle, isort, bugbear, pyupgrade, bandit subset)
uv run ruff format --check .                         # 4. formatting (120 columns)
uv run pytest -ra                                    # 5. tests
docker build -t lung-cancer-research-api:ci .        # 6. image (not pushed); then the smoke checks, see below
uvx pip-audit==2.10.1 -r requirements.txt --require-hashes --disable-pip   # 7. known vulnerabilities
docker run --rm -v "${PWD}:/repo" ghcr.io/gitleaks/gitleaks:v8.30.1 git /repo --redact   # 8. secrets in history
```

CI runs on every push and on pull requests to `main`, in three jobs: lint+tests, Docker, and security. It publishes
nothing and needs no secrets. Actions are pinned by commit SHA and images by digest. To update one, take the new
tag's SHA from GitHub (`gh api repos/OWNER/REPO/commits/TAG --jq .sha`).

Ruff covers the maintained code: `src/`, `api/`, `app.py`, `tests/` and the scripts written for the final pipeline.
The historical and midterm scripts (`scripts/modelling.py`, the EDA scripts, `legacy/` and others listed in
`pyproject.toml`) are excluded on purpose. They are kept byte-for-byte as they produced the recorded results. Type
checking is not configured: the code is mostly unannotated, and a checker would mostly add noise at this size.

## Tests

| Marker / file | Needs | Runs in CI |
| --- | --- | --- |
| unit tests (most of `tests/`) | nothing: synthetic data generated in `tests/conftest.py` | yes |
| `tests/test_end_to_end.py` | nothing: synthetic cohort; runs `cv.run → final.train → final.evaluate_test → CLI predict` with `LCP_ROOT` set to a temp dir (about 10 s) | yes |
| `tests/test_verify_report.py` | nothing: synthetic evidence files | yes |
| `data` (`requires_data`) | `data/processed/cohort.csv.gz` | yes, when the cohort could be built |
| `artifact` (`requires_artifact`) | `models/final_v1/` (committed) | yes |
| `docker` | a running container and `LCP_API_URL` | no (CI smoke-tests with curl instead) |

```powershell
uv run pytest tests/test_end_to_end.py -q
$env:LCP_API_URL = "http://localhost:8000"; uv run pytest -m docker     # bash: LCP_API_URL=http://localhost:8000 uv run pytest -m docker
```

The synthetic data is generated in memory or in pytest's temp folders, and every id starts with `SYNTH_`. It is never
written under `results/` or `models/`. The end-to-end test asserts that it runs in an isolated root.

## Docker

```powershell
docker compose up -d --build
uv run python scripts/docker_smoke.py               # 11 checks -> results/docker_smoke/docker_smoke.json (refuses results/final_v1/)
docker compose down
```

The base image is pinned by digest in the `Dockerfile`. To update it, `docker pull python:3.13.X-slim`, read
`docker image inspect --format '{{json .RepoDigests}}'`, replace the digest, then rebuild and smoke-test.

## Rules that protect the research results

- Never run `evaluate-test` (it refuses anyway), and never run `train` or `cv` against the real root unless you mean
  to make a new run version. Use `LCP_ROOT` for experiments.
- New analyses write to their own folder (for example `results/experimental_v2/`), never into `results/final_v1/`.
- A change to `src/lung_cancer_pipeline/config.py` is a methodology change: record it in `docs/methodology.md`.
