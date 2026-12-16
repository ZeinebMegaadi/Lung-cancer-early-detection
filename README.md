# Lung-cancer history research project

This repository studies whether NHIS 2019–2023 survey answers identify adults who report a lifetime lung-cancer
history. It is research software, not a diagnostic, screening, early-detection, or future-risk tool.

## Start here

**Developers and AI coding agents:** read [`docs/AI_AGENT_HANDOFF.md`](docs/AI_AGENT_HANDOFF.md) before making
changes. It records the verified implementation state, remaining work, constraints, and validated commands.

## Main references

- [API contract](docs/API_REFERENCE.md) — endpoints, schemas, errors, uploads, and configuration.
- [Platform guide](docs/PLATFORM_GUIDE.md) — website flows, contributions, admin lifecycle, and privacy.
- [Development and CI](docs/DEVELOPMENT.md) · [Reproducibility](docs/REPRODUCIBILITY.md) ·
  [Docker deployment](docs/DOCKER_DEPLOYMENT.md).
- [Model card](docs/model_card.md) · [Methodology](docs/methodology.md) ·
  [Research report](docs/report/project_research_report.pdf).
- [Research limitations](docs/STATISTICAL_LIMITATIONS_AND_SURVEY_DESIGN.md) ·
  [Temporal validation protocol (not run)](docs/TEMPORAL_VALIDATION_PROTOCOL.md).

## Local quick start

Requires Python 3.13 and `uv`:

```powershell
uv sync --locked --all-extras
uv run pytest -ra
uv run uvicorn api.main:app --host 127.0.0.1 --port 8000
```

The API and bundled website are served at `http://127.0.0.1:8000/`; interactive API documentation is at `/docs`.
Docker Compose is also available with `docker compose up -d --build`. Read the handoff and deployment guide first;
the current worktree may contain uncommitted changes.

## Research and model safeguards

`final_v1` is the approved frozen model. Do not retrain, overwrite, retune, or change its feature set or threshold.
The held-out evaluation has already been run once; do not repeat it or use its data for new model decisions. Preserve
manifests, hashes, and evaluation evidence. Use synthetic data for demonstrations.

The target is self-reported lifetime history in a cross-sectional survey. The project is not clinically validated
and does not estimate future cancer incidence or individual clinical risk.
