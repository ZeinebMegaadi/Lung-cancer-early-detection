# Model card: `lr_reduced@final_v1+8aa1ec783746`

Following Mitchell et al. (2019). The authoritative machine-readable record is `models/final_v1/lr_reduced.json`.

| | |
| --- | --- |
| **Model** | L2 logistic regression (C = 0.1), unweighted, in one scikit-learn pipeline: ever-smoking derivation → age median imputation (54) → one-hot encoding → standardisation → model |
| **Artifact** | `models/final_v1/lr_reduced.skops` (skops, type allow-list) + manifest with SHA-256 `8aa1ec783746…` |
| **Output** | probability, on the unweighted NHIS sample scale, that an adult with these answers **reports** a lifetime lung-cancer diagnosis; flag at threshold 0.00975 (training out-of-fold recall 0.60) |
| **Inputs** | age (18–85 or null), sex, race_ethnicity, education, income_group, smoking_status, ever_ecigarette, asthma, hypertension, heart_disease, diabetes (`Unknown` allowed where answers can be missing) |
| **Training data** | NHIS 2019–2023 corrected cohort, training split: 111,565 adults, 459 cases (0.41%) |
| **Intended use** | research and teaching: describing associations with a reported lung-cancer history; demonstrating a leakage-safe, reproducible pipeline |
| **Out of scope** | diagnosis, screening, triage, early detection, future-risk prediction, individual risk communication, clinical/insurance decisions, other populations or years |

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

## Limitations

- **Target:** lifetime self-reported history. Cases are prevalent survivors, and misclassification is possible.
- **Reverse causation:** features are reported at interview. The reduced set is less prone to reverse causation, but
  it is not pre-diagnosis.
- **Bias:** survivor bias. Socio-demographic associations may reflect access to diagnosis and survival. Small groups
  have few cases. Subgroup calibration checked only post hoc, by age band, on training rows.
- **Calibration:** on the sample scale (0.41%), not the US population's (about 0.31% weighted). Good overall, not
  within age bands: post hoc training out-of-fold O/E 0.41 at 18–49 and 1.20 at 65–74 (age enters linearly).
- **Validation:** internal only (grouped CV and one split of the same survey). Weighted metrics are not design-based.
  The bootstrap holds the model fixed.
- **Not a diagnostic or early-detection tool:** the model has never observed anyone before their diagnosis.
