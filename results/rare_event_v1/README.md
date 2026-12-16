# rare_event_v1: class-imbalance strategies, thresholds, subgroups (training rows only)

Produced by `python scripts/rare_event_study.py` on 2026-12-06. **final_v1 is unchanged. No test rows were read
(`test_rows_used: 0`), and no model was saved.** For the interpretation, see
[docs/RARE_EVENT_REPORT.md](../../docs/RARE_EVENT_REPORT.md).

| File | Content |
| --- | --- |
| `fold_metrics.csv` | 16 strategies + the proxy rule × 25 outer folds: AP, ROC-AUC, log-loss, Brier, O/E, calibration intercept/slope; recall, precision, specificity, F1, MCC, balanced accuracy, accuracy, flagged %, confusion counts at `fixed_0.5`, `recall_0.60` and `max_f1` (thresholds from inner training folds) |
| `strategy_summary.csv` | mean, SD, min, max per strategy; SD of repetition means; paired AP and log-loss comparison against unweighted LR |
| `paired_nadeau_bengio.csv` | paired AP and log-loss differences vs unweighted LR with Nadeau–Bengio corrected 95% intervals for repeated CV (added 2026-12-06; `python scripts/rare_event_study.py --paired-only` recomputes it from `fold_metrics.csv`, without refitting) |
| `reliability_rep0.csv` | calibration bins (deciles) per strategy, repetition-0 out-of-fold predictions (aggregates) |
| `threshold_sweep_final_v1.csv` | final_v1 primary model, training OOF (5 repetitions): decisions over a threshold grid |
| `subgroups_final_v1.csv` | final_v1 at the frozen threshold by sex, race/ethnicity, income and age band (Wilson 95% CI, reliability flag) |
| `permutation_importance_final_v1.csv` | AP drop and log-loss increase when each input field is shuffled (repetition-0 folds) |
| `figures/` | strategies vs AP and calibration slope; threshold sweep; calibration curves; permutation importance |
| `run.json` | seed, folds, C, strategies, threshold rules, versions, cohort hash |

**Harness check:** the `lr_unweighted` strategy reproduces final_v1's CV summary exactly (AP 0.02441 ± 0.00511).
Every file holds aggregates only, so there are no participant-level rows.
