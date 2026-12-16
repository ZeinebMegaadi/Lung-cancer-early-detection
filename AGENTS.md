# Instructions for AI coding agents

- Before making changes, read [`docs/AI_AGENT_HANDOFF.md`](docs/AI_AGENT_HANDOFF.md). It is the authoritative project handoff; follow it rather than duplicating its details here.
- Before editing, inspect `git status`, the current branch, and existing uncommitted changes. Preserve all pre-existing work.
- Never use destructive Git operations. Do not commit, push, merge, or deploy without explicit authorization.
- Treat `final_v1` as frozen: never refit, overwrite, or silently replace it. Do not change its threshold, features, preprocessing, or hyperparameters without explicit research approval. Never use held-out test data for model selection, tuning, or threshold choice, and do not rerun held-out evaluation. Preserve model manifests, hashes, evaluation evidence, and report provenance; keep candidate experiments separate.
- Do not describe this project or its model as a clinically validated tool, diagnostic system, screening tool, early-detection system, or predictor of future lung cancer risk. The outcome is self-reported lifetime lung cancer history in NHIS data. Keep all scientific and clinical claims consistent with the limitations documented in `docs/AI_AGENT_HANDOFF.md`.
- Verify claims against the actual source code and tests; do not rely on stale documentation alone.
- Make focused changes, run relevant tests, and report the files changed and the verification actually performed, including results.
- When the actual status of remaining work changes, update [`docs/AI_AGENT_HANDOFF.md`](docs/AI_AGENT_HANDOFF.md).
