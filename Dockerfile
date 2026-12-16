# Research inference service: FastAPI + the shared lung_cancer_pipeline package.
# The image holds code only: no NHIS data and no model. The artifact folder (models/final_v1, produced by
# `python -m lung_cancer_pipeline train`) is mounted read-only at /models (see docker-compose.yml).
# Base image pinned by digest (python:3.13.18-slim, read with `docker image inspect` on 2026-12-04); to update, pull the
# new tag, take its RepoDigest and re-run the tests and scripts/docker_smoke.py.
FROM python:3.13.18-slim@sha256:168d3a5d10f2152f8e8d77b6843ac82c22a846cfefeef7afdf9aa630404e82a7

ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 PIP_DISABLE_PIP_VERSION_CHECK=1 \
    MODEL_DIR=/models PYTHONPATH=/app/src LCP_STATE_DIR=/data/state
WORKDIR /app

# requirements-api.txt is exported from uv.lock with hashes: every package version and file is fixed
COPY requirements-api.txt .
RUN pip install --require-hashes --only-binary=:all: -r requirements-api.txt \
    && useradd --create-home --uid 10001 app \
    && mkdir -p /data/state && chown app:app /data/state

COPY src/ src/
COPY api/ api/
# website + the AGGREGATE evidence it displays (selected in .dockerignore; no participant-level files)
COPY web/ web/
COPY results/ results/
COPY docs/ docs/
COPY data/clean/data_dictionary.csv data/clean/
USER app
# website state (contributions, snapshots, candidate models); a named volume in docker-compose.yml
VOLUME /data/state

EXPOSE 8000
HEALTHCHECK --interval=15s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4)"
CMD ["uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
