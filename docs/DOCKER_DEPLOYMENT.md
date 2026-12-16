# Docker deployment

The research API and website in one container. The image holds code, the website and aggregate evidence. It holds
**no NHIS data and no model**: the frozen artifact folder is mounted read-only at run time.

## Verified on 2026-12-15

Environment: Docker Desktop on Windows 11, engine 29.1.5. Image built from the current working tree as
`lung-cancer-research-api:handoff`, and again through Compose as `lung-cancer-research-api:1.1.0`.

| Check | Command | Result |
| --- | --- | --- |
| Build | `docker build -t lung-cancer-research-api:handoff .` | exit 0; 178 MB; user `app` |
| Start + health | `docker run -d -p 127.0.0.1:8001:8000 -v "<repo>/models/final_v1:/models:ro" …` | `healthy` after about 8 s; `/health` serves `lr_reduced@final_v1+8aa1ec783746`, SHA-256 `8aa1ec78…` |
| Smoke test (11 checks) | `python scripts/docker_smoke.py http://127.0.0.1:8001 --out results/handoff_audit/docker_smoke.json` | 11/11 pass; container vs local probability difference 2.1e-17 |
| Same via Compose | `docker compose up -d --build`; `python scripts/docker_smoke.py --out results/handoff_audit/docker_compose_smoke.json`; `docker compose down -v` | 11/11 pass |
| Synthetic prediction | `POST /api/predict` with `examples/request.json` | 200; probability 0.00736; `research_only: true`; 4 limitations |
| Invalid input | `POST /api/predict` with `examples/invalid_request.json` | 422 |
| Admin without token | `GET /api/contributions` | 503 "administration is disabled" |
| Admin with token set (`-e LCP_ADMIN_TOKEN=…`) | wrong token / no header / right token | 401 / 401 / 200 |
| Registry | `GET /api/results` | 200; 442 values |
| Batch CSV / XLSX | `POST /api/predict/batch` with `examples/demo/batch_unlabelled.{csv,xlsx}` | 200; 297 scored, 3 rows excluded with errors |
| Document | `POST /api/documents/extract` with `examples/demo/person_document.pdf` | 200; 8 explicit, 2 inferred, 1 ambiguous; no score |
| Wrong file type / chunked upload | `.json` to batch / `Transfer-Encoding: chunked` | 400 / 411 |
| Website, figure, OpenAPI | `/`, `/api/figures/cv_pr_roc`, `/openapi.json` | 200 |
| Mounts | `docker inspect` | `/models` read-only, `/data/state` read-write |
| Logs | `docker logs` | JSON lines with event names and counts; no uploaded values found |
| Shutdown | `docker stop` | about 1 s, exit code 0, "Application shutdown complete" |
| Live-container pytest | `LCP_API_URL=http://127.0.0.1:8001 pytest -m docker` | 1 passed |
| Frozen artifact | SHA-256 of `models/final_v1/*` before vs after | unchanged |

GitHub Actions also builds and smoke-tests the image (`.github/workflows/ci.yml`, job `docker`). **That workflow has
not been observed running on GitHub.** The results above are local only.

## Build and run

```powershell
docker compose up -d --build                         # builds lung-cancer-research-api:1.1.0; http://127.0.0.1:8000
docker compose ps                                    # STATUS should become (healthy)
uv run python scripts/docker_smoke.py                # 11 checks -> results/docker_smoke/docker_smoke.json
docker compose logs -f api                           # JSON log lines
docker compose down                                  # keeps the platform-state volume
docker compose down -v                               # also deletes contributions/candidates in that volume
```

Without Compose:
```powershell
docker build -t lung-cancer-research-api:local .
docker run -d --name lcp -p 127.0.0.1:8000:8000 -v "${PWD}/models/final_v1:/models:ro" -v lcp-state:/data/state lung-cancer-research-api:local
# Git Bash on Windows: prefix with MSYS_NO_PATHCONV=1 and use "$(pwd -W)" instead of ${PWD}
docker stop lcp; docker rm lcp
```

## Image design

| Aspect | Setting |
| --- | --- |
| Base | `python:3.13.18-slim` pinned by digest in the `Dockerfile` |
| Dependencies | `requirements-api.txt` (exported from `uv.lock`), installed with `--require-hashes --only-binary=:all:` |
| User | non-root `app` (uid 10001) |
| Model | not in the image; `MODEL_DIR=/models`, mounted read-only from `models/final_v1`. Verified (SHA-256, skops allow-list, library versions) at start-up, or the service does not start |
| State | `LCP_STATE_DIR=/data/state`, the volume `platform-state` (contributions, snapshots, candidates, registry) |
| Evidence shown on the website | selected aggregate files only (see `.dockerignore`): CV/test summaries, figures, `results/rare_event_v1/`, `results/registry/`, `docs/*.md`. No out-of-fold or test predictions. |
| Port | 8000 in the container. Compose publishes `127.0.0.1:8000` only. |
| Health | `HEALTHCHECK` polls `/health` every 15 s |
| Logs | stdout, one JSON object per line; uvicorn access log off (the app logs requests itself without query values) |
| Shutdown | uvicorn handles SIGTERM; `docker stop` completes in about 1 s |

## Environment variables and secrets

| Variable | Use |
| --- | --- |
| `LCP_ADMIN_TOKEN` | Enables admin routes if it is at least 16 characters. Compose reads it from your shell or an untracked `.env` file (`LCP_ADMIN_TOKEN=…`). Never commit it. Leave it unset for a demonstration. |
| `LCP_CORS_ORIGINS` | Comma-separated origins allowed to call the API from a browser. Unset = same origin only. Add it under `environment:` in Compose. |
| `MODEL_DIR`, `LCP_STATE_DIR` | Already set in the image. Change them only together with the mounts. |

## Before exposing it beyond localhost

The container is a research demonstration bound to 127.0.0.1. To serve it to others:
- put a reverse proxy in front for TLS, rate limiting, a request-size limit of about 6 MB and access logs;
- keep the admin routes unreachable from outside, or leave the token unset;
- set `LCP_CORS_ORIGINS` to the exact frontend origin;
- consider `--read-only --tmpfs /tmp`, since only `/data/state` should need to be writable (not tested here);
- back up the `platform-state` volume if contributions matter.

There is no ethics or data-protection basis for real health records. Use synthetic data only.

## Updating the base image

`docker pull python:3.13.X-slim`, read `docker image inspect --format '{{json .RepoDigests}}'`, replace the digest in
the `Dockerfile`, rebuild, and run the smoke test and `pytest -m docker`. Do not change scikit-learn or skops in
`requirements-api.txt`. The artifact would no longer load, and that is a new model version.

## Known issues

- `/health` reports `package_version` 1.0.0 (`pyproject.toml`), while Compose tags the image 1.1.0. The tag is the
  platform version. Align them in a later release if it confuses deployers.
- The record `results/final_v1/verification/docker_smoke.json` comes from the run of 2026-12-04. It differs from the
  committed version of 2026-12-03 (a re-run with all checks passing; only the image id and timestamps changed). It
  is kept as found. `scripts/docker_smoke.py` now writes elsewhere and refuses paths under `results/final_v1/`.
