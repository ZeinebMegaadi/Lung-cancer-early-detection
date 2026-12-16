# Model card: `lr_reduced@final_v1+8aa1ec783746`

Following Mitchell et al. (2019). The authoritative machine-readable record is `models/final_v1/lr_reduced.json`.

| | |
| --- | --- |
| **Model** | L2 logistic regression (C = 0.1), unweighted, in one scikit-learn pipeline: ever-smoking derivation → age median imputation (54) → one-hot encoding → standardisation → model |
| **Artifact** | `models/final_v1/lr_reduced.skops` (skops, type allow-list) + manifest with SHA-256 `8aa1ec783746…` |
| **Output** | probability, on the unweighted NHIS sample scale, that an adult with these answers **reports** a lifetime lung-cancer diagnosis; flag at threshold 0.00975 (training out-of-fold recall 0.60) |
| **Inputs** | age (18–85 or null), sex, race_ethnicity, education, income_group, smoking_status, ever_ecigarette, asthma, hypertension, heart_disease, diabetes (`Unknown` allowed where answers can be missing) |
| **Training data** | NHIS 2019–2023 corrected cohort, training split: 111,565 adults, 459 cases (0.41%) |
| **Intended use** | research and teaching: describing associations with a reported lung-cancer history in NHIS 2019–2023; demonstrating a leakage-safe, reproducible pipeline |
| **Prohibited uses** | diagnosis, screening or screening eligibility, triage, early detection, future-risk prediction, telling any individual their "risk", clinical, insurance, employment or other decisions about people, ranking or targeting demographic groups, and use in other populations or years without new validation |
| **Environment** | loads only under scikit-learn 1.9.1 / skops 0.16.0 (recorded in the manifest; enforced by `artifacts.load`); install from `uv.lock` or `requirements-api.txt` |

## Performance

| | AP | ROC-AUC | O/E | Calibration slope |
| --- | --- | --- | --- | --- |
| Repeated CV (25 folds, mean ± SD) | 0.024 ± 0.005 | 0.855 ± 0.017 | 1.00 | 0.99 |
| Held-out test (once; 27,962 / 111) | 0.025 (row 95% 0.019–0.040; PSU 0.018–0.039) | 0.867 (0.840–0.892) | 0.97 | 1.05 (0.91–1.21) |

At the frozen threshold on test, the model flags 12.4% of adults, with recall 0.62 (0.53–0.71), precision 0.020 and
specificity 0.878. The USPSTF-age/ever-smoking proxy flags 21.8%, with recall 0.67 and precision 0.012.

**Sensitivity:**

- The full feature set reaches AP 0.048 (CV) and 0.067 (test). That is an upper bound, because it includes possibly
  post-diagnosis features.
- XGBoost reaches AP 0.022 (CV) and 0.024 (test), with a slope of about 0.8–0.9.
- With only recent-diagnosis cases (≤ 2 years), test ROC-AUC is 0.848.

**Class-imbalance alternatives (CV, training rows only; [RARE_EVENT_REPORT.md](RARE_EVENT_REPORT.md)):**

- Class weights (5, 20, balanced), random over- and undersampling, random forests, positively weighted XGBoost and
  sigmoid or isotonic recalibration all give **equal or lower AP** (0.021–0.024 vs 0.024).
- Weighting and resampling inflate the probabilities (O/E down to 0.014) and do not improve decisions at an equal
  training-chosen recall.
- The unweighted model was kept.
- Adding the three regional variables gives +0.0012 AP (19/25 folds). The 95% interval, corrected for repeated CV,
  is −0.0009 to +0.0033, so the gain is not established. This is exploratory and has not been adopted.

**Subgroups (training OOF, frozen threshold):** recall is 0.58 for female and 0.63 for male adults; 0.43 (95%
0.35–0.52) for high-income adults versus 0.62–0.71 for the other income groups (difference from the others combined
−0.22, 95% −0.32 to −0.12; lower in all 5 repetitions and 24 of 25 folds); 0.44 on only 39 cases for Black adults.
The repetitions and folds re-use the same 122 high-income cases (89% get the same flag in every repetition): they
show the gap is not tied to one split, not that it is precisely estimated. The interval still excludes zero with a
PSU-cluster bootstrap (−0.32 to −0.14), survey weights (−0.18; −0.29 to −0.08) and a Bonferroni correction for
choosing the most extreme of four groups (−0.35 to −0.09). Only 2 of 83 never-smoking cases are flagged (95% 0.01–0.08
recall): **a low score does not rule out a lung-cancer history, especially for a never-smoker.** Precision is about
0.02 in every adequately sized group. High-income adults get lower predicted risks, consistent with their lower
prevalence and the smaller share of their cases who ever smoked (0.71 vs 0.82–0.83); the gap narrows but remains
among ever-smokers (0.61 vs 0.70–0.85). Post hoc, descriptive and mostly unweighted. It does not identify a cause
and is not a fairness assessment ([results/experimental_v4/](../results/experimental_v4/README.md),
[results/subgroup_uncertainty_v1/](../results/subgroup_uncertainty_v1/README.md)).

**Website:** `docs/PLATFORM_GUIDE.md`. The website serves this model by default. Candidates trained on uploaded data
are separate, versioned artifacts that an administrator must approve and deploy explicitly. This model's files are
never modified.

## Limitations

- **Target:** lifetime self-reported history. Cases are prevalent survivors, and misclassification is possible.
- **Reverse causation:** features are reported at interview. The reduced set is less prone to reverse causation, but
  it is not pre-diagnosis.
- **Bias:** survivor bias. Socio-demographic associations may reflect access to diagnosis and survival.
  Exploratory training-only subgroup checks ([results/experimental_v2/](../results/experimental_v2/README.md)): O/E is
  near 1 for every sex and race/ethnicity group, **largely by construction** (they are model inputs). AIAN, Asian,
  Hispanic and "Other or multiple" each have fewer than 20 training cases, so nothing can be concluded for them. No
  fairness claim is made.
- **Calibration:** on the sample scale (0.41%), not the US population's (about 0.31% weighted). Good overall, not
  within age bands: training out-of-fold O/E 0.41 (95% 0.22–0.68; 14 cases) at 18–49 and 1.20 (1.02–1.40) at 65–74,
  the same in all five CV repetitions. Restricted cubic splines for age did not improve log-loss and moved the band
  ratios only partly towards 1 (18–49: 0.52 with 5 knots); an age × ever-smoking interaction changed nothing; ten-year
  age-band indicators reach 0.86 at 18–49 without improving log-loss. The pattern holds for every band boundary
  tested. The miscalibration remains and its cause is not established.
- **Validation:** internal only (grouped CV and one split of the same survey). Weighted metrics are not design-based.
  The bootstrap holds the model fixed. A temporal validation on NHIS 2024–2025 is proposed, not done
  ([protocol](TEMPORAL_VALIDATION_PROTOCOL.md)).
- **Self-report and timing:** the outcome may be misclassified, and age at interview is not age at diagnosis.
- **Not a diagnostic or early-detection tool:** the model has never observed anyone before their diagnosis.
