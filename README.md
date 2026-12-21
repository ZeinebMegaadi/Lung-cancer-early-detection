# Lung-cancer history research project

This repository studies whether NHIS 2019–2023 survey answers identify adults who report a lifetime lung-cancer
history. It is research software, not a diagnostic, screening, early-detection, or future-risk tool.

## Start here

**Developers and AI coding agents:** read [`docs/AI_AGENT_HANDOFF.md`](docs/AI_AGENT_HANDOFF.md) before making
changes. It records the verified implementation state, remaining work, constraints, and validated commands.

## The website

The API serves a local research website with these pages: dashboard, overview, performance, predict, document,
batch, contribute, admin and documentation. The screenshots below were taken on 20 December 2026 using only the
synthetic files in [`examples/demo/`](examples/demo/). The model shown is the frozen `final_v1` at its recall-0.60
threshold.

![Dashboard with the headline final_v1 results and the decorative 3D lung](docs/report/figures/web_dashboard.jpg)

*Dashboard. The headline numbers are read from the saved `final_v1` evidence. The 3D lung is a procedurally generated
illustration, not patient data.*

<table>
<tr>
<td width="50%"><img src="docs/report/figures/web_performance.png" alt="Threshold explorer on the performance page"></td>
<td width="50%"><img src="docs/report/figures/web_admin_report.png" alt="Experiment report for a candidate model"></td>
</tr>
<tr>
<td><em>Threshold explorer at the frozen operating point. It uses out-of-fold predictions on the training rows; the
held-out test results are shown separately.</em></td>
<td><em>Experiment report for a candidate trained on a synthetic contribution. A score on a split of uploaded data
says nothing about NHIS adults.</em></td>
</tr>
<tr>
<td><img src="docs/report/figures/web_predict.png" alt="Score and explanation for one synthetic example"></td>
<td><img src="docs/report/figures/web_document.png" alt="Values extracted from a document, before review"></td>
</tr>
<tr>
<td><em>One score, with the limitations printed next to it. The explanation is the model's arithmetic, not a
cause.</em></td>
<td><em>Values extracted from a synthetic document. Each field carries a status, and nothing is scored until every
value is confirmed.</em></td>
</tr>
<tr>
<td><img src="docs/report/figures/web_batch.png" alt="Validation report and scores for a synthetic dataset"></td>
<td><img src="docs/report/figures/web_admin_registry.png" alt="Model registry after a candidate was deployed"></td>
</tr>
<tr>
<td><em>Batch validation and scoring of a synthetic CSV. Each excluded row is listed with its reason.</em></td>
<td><em>Model registry. Candidates are kept separate from the approved model, and roll-back restores
<code>final_v1</code>.</em></td>
</tr>
</table>

The website runs locally only (`127.0.0.1`) and is not deployed publicly; see the
[platform guide](docs/PLATFORM_GUIDE.md) for each workflow.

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
Docker Compose is also available with `docker compose up -d --build`; read the
[deployment guide](docs/DOCKER_DEPLOYMENT.md) first. The admin pages need the `LCP_ADMIN_TOKEN` environment variable
(see the [demo guide](docs/DEMO_GUIDE.md)).

## Research and model safeguards

`final_v1` is the approved frozen model. Do not retrain, overwrite, retune, or change its feature set or threshold.
The held-out evaluation has already been run once; do not repeat it or use its data for new model decisions. Preserve
manifests, hashes, and evaluation evidence. Use synthetic data for demonstrations.

The target is self-reported lifetime history in a cross-sectional survey. The project is not clinically validated
and does not estimate future cancer incidence or individual clinical risk.
