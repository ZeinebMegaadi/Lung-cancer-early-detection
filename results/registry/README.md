# Results registry (derived; do not edit by hand)

Built by `python scripts/build_results_registry.py` from saved outputs only; nothing is fitted or typed in.

| File | Content |
| --- | --- |
| `verified_results.json` | every registered value with its source file, selector and description; SHA-256 of each source at build time; the master experiment table |
| `experiment_master_table.csv`, `.md` | one row per experiment (E1, E2, E3, final_v1 CV, final_v1 test, rare_event_v1, regional ablation, experimental_v2-v4) |

The registry never modifies a historical output. If a source file changes, `tests/test_results_registry.py` fails
until the registry is rebuilt and the change explained. Consumers: `docs/report/build.py` (`\R{reg-...}` macros, the
master, income and band-boundary tables; overlapping values are cross-checked), `api/main.py` (`/api/results` and
the post-freeze limitations shown on the website).

`data/processed/cohort_summary.json` is a git-ignored local build output; its hash is recorded, and the tests skip it
where it is absent.
