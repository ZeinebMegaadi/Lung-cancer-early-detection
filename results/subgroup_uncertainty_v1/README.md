# subgroup_uncertainty_v1: how firm are the post-freeze subgroup findings?

Script: `scripts/subgroup_uncertainty.py` (about 30 s). Training rows only (`test_rows_used: 0`). No model is fitted.
It uses final_v1's saved out-of-fold predictions (`results/final_v1/cv/oof_all.csv.gz`, repetition 0) and the
frozen threshold 0.009752910401242721. Post hoc, written 2026-12-15 during the handoff audit.

| File | Content |
| --- | --- |
| `recount_checks.csv` | every subgroup number quoted in the report, recounted from the OOF predictions and compared with the results registry (all match) |
| `subgroup_intervals.csv` | for six statistics: the report's interval (rows independent), a stratified PSU-cluster bootstrap (unweighted), the survey-weighted estimate with its PSU-cluster bootstrap, and for the income difference a Bonferroni-adjusted Newcombe interval |
| `income_gap_by_repetition.csv` | high-income vs other recall in each of the 5 CV repetitions |
| `run.json` | settings, PSU/strata counts, and the share of high-income cases with the same flag in all 5 repetitions |

## Results

| Statistic | Estimate | Rows independent | PSU-cluster bootstrap | Weighted (PSU bootstrap) |
| --- | --- | --- | --- | --- |
| Recall difference, high income − others | −0.22 | −0.32 to −0.12 (Newcombe) | −0.32 to −0.14 | −0.18 (−0.29 to −0.08) |
| ... with Bonferroni (4 comparisons) | | −0.35 to −0.09 | | |
| Recall, never-smoking cases (2/83) | 0.02 | 0.01 to 0.08 (Wilson) | 0.00 to 0.06 | 0.07 (0.00 to 0.16) |
| O/E, age 18–49 (14 cases) | 0.41 | 0.23 to 0.69 (exact Poisson) | 0.21 to 0.62 | 0.32 (0.15 to 0.52) |
| O/E, age 65–74 (159 cases) | 1.20 | 1.02 to 1.40 (exact Poisson) | 1.02 to 1.38 | 1.18 (0.97 to 1.40) |

What this shows:

1. **The headline numbers are correct.** All 20 recounts match the registry: income cases 73/119/145/122, recall
   0.62/0.71/0.64/0.43, never-smokers 2/83, age-band cases and O/E, and 5 race/ethnicity groups under 20 cases.
2. **Repeated CV is not independent replication.** The gap is −0.22 to −0.26 in the five repetitions, but they score
   the same 122 high-income cases, and 89% of those cases receive the same flag every time. The agreement shows that
   the gap does not depend on one particular split. It cannot show that the gap is estimated precisely.
3. **Clustering barely changes these case-level intervals.** The 459 cases are spread over 713 PSUs, and the
   bootstrap widths are 0.77–0.95 times the independent-row widths. The bootstrap draws n_h PSUs per stratum, which
   understates variance slightly (by a factor of about (n_h − 1)/n_h, with about 12 PSUs per stratum).
4. **Weighting changes two estimates.** The income difference shrinks to −0.18, and its interval still excludes
   zero. The 65–74 under-prediction is no longer distinguishable from 1. The under-50 over-prediction holds in every
   version.
5. **What none of these intervals include:** the variability from refitting the model (predictions are held fixed),
   full design-based variance (Taylor linearisation or replicate weights), and the fact that these analyses were
   chosen after the test evaluation. They are descriptive. They say nothing about cause, and they do not amount to a
   fairness assessment.
