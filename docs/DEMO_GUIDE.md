# Presentation guide

A practical checklist for presenting the project. The full argument is in
[report/project_research_report.pdf](report/project_research_report.pdf) (Section 13.1 gives the slide order).

## Before the presentation (10 minutes, once)

```powershell
.venv\Scripts\Activate.ps1
python -m pytest -q                              # expect: 52 passed (51 + 1 skipped if Docker is not up)
docker compose up -d --build                     # API on http://localhost:8000
python scripts/docker_smoke.py                   # expect: all_passed true, 11/11
```

Leave Docker Desktop running. The frozen model (`models/final_v1/`) is in the repository, so no data or retraining
is needed for the demo. Do **not** run `evaluate-test`
again.

## Files to have open

| What | File |
| --- | --- |
| Report | `docs/report/project_research_report.pdf` |
| Cohort flow | report Figure 1 |
| Key “why modest” table | report Table “How much each layer of information adds” (Section 7) |
| CV results | `results/final_v1/figures/cv_discrimination_by_fold.png`, `cv_reduced_vs_full.png`, `cv_calibration.png` |
| Test results | `results/final_v1/figures/test_pr_roc.png`, `test_confusion.png` |
| Recent-diagnosis check | `results/final_v1/figures/cv_recent_vs_all.png` |
| Historical E1/E2 | `results/modelling/figures/e1_ap_by_fold.png`, `e2_outer_ap.png` |
| API docs | <http://localhost:8000/docs> |

## Docker API demo (2 minutes)

```powershell
curl.exe http://localhost:8000/health
curl.exe -X POST http://localhost:8000/predict -H "content-type: application/json" --data "@examples/request.json"
curl.exe -X POST http://localhost:8000/predict -H "content-type: application/json" --data "@examples/invalid_request.json"
docker compose logs --tail 5 api
```

1. `/health` shows the model version `lr_reduced@final_v1+8aa1ec783746` and the artifact SHA-256: the exact file
   that was tested.
2. A valid request returns a probability of about 0.0074 for the 62-year-old former smoker in the example. That is
   about 1.8× the training prevalence and below the threshold 0.0098.
3. The invalid request returns `422` naming three problems: age 17, sex "Other", and the missing `diabetes` field.
4. The logs are structured JSON lines.

Alternative visual demo: `python -m streamlit run app.py`. It uses the same `predict.py`.

## What the model output means

- `probability`: the estimated chance, **in the NHIS sample**, that an adult with these answers *reports having ever
  been told* they had lung cancer. Not a diagnosis, not future risk.
- `above_threshold`: the score is above the cut-off chosen on training data to find about 60% of reported histories.
  About 98 of 100 flagged adults are not cases.
- `ratio_to_training_prevalence`: how many times the sample average (0.41%) the score is.

## What to say about the metrics

- **Prevalence 0.41%**, so accuracy is meaningless: "always no" is 99.6% accurate.
- **AP is the headline.** No-skill AP is about 0.004. The primary model reaches 0.024 in CV and 0.025 on test, about
  6× chance. That is modest, and we say so.
- **ROC-AUC 0.86–0.87** looks strong only because false alarms are compared with ~28,000 non-cases. Precision, about
  0.02, is the honest everyday number.
- **Calibration is good overall** on the sample scale (slope ≈ 1, test 1.05 with 95% 0.91–1.21; O/E ≈ 1). It is
  **not** good within age bands: it over-predicts under 50 (O/E 0.41) and under-predicts at 65–74 (O/E 1.20), because
  age enters linearly (post hoc, training rows). Good overall calibration does not make the model clinically useful.
- **Full feature set AP ≈ 0.05–0.07:** higher, but it uses answers that can follow a diagnosis (COPD, health, BMI,
  quitting). It is an upper bound, not our result.
- **The test set confirms CV.** With 111 cases the AP interval is 0.019–0.040, wide enough that it cannot rank models.

## Likely questions and honest answers

| Question | Answer |
| --- | --- |
| Is this early detection? | No. Cases were already diagnosed when interviewed (median 3 years before). That needs prospective data. |
| Why is performance so low? | The outcome is rare, age and smoking carry most of the signal, and the target is a lifetime history held by survivors. More complex models and tuning did not help (E1, E2, XGBoost). |
| Why logistic regression and not XGBoost? | Pre-specified for parsimony, calibration and interpretability. XGBoost was no better (higher AP in 6 of 25 folds) and less well calibrated (slope 0.81). |
| Why not use COPD if it helps? | It may be a consequence of the cancer work-up. NHIS does not date it, so we report it as a sensitivity analysis and upper bound. |
| Did you tune on the test set? | No. Everything was chosen on training rows. The test set was evaluated once, by a command that refuses to run twice. We disclose that the test rows were described (not modelled) during the midterm. |
| You changed the C-selection rule. Isn't that tuning? | It was changed after a training-only CV run showed AP cannot choose C (it over-shrank probabilities), before any final model or test use. The superseded run is kept and documented. |
| Are the cases recent survivors only? | No. Only 219 of 570 were diagnosed ≤ 2 years before interview. A sensitivity analysis with only those cases gives a similar ROC-AUC (CV 0.84 vs 0.86; test 0.85 vs 0.87), so the result is not mainly about long-term survivors. It cannot show that features precede the cancer: recent cases also answered after diagnosis. |
| Is it calibrated for everyone? | Overall yes; not by age. A post hoc training-only check shows O/E 0.41 under 50 and 1.20 at 65–74. A non-linear age term would be a new model version, not a change to the frozen one. |
| How do we know the test set was used once? | The command refuses to run twice; its lock file records the hashes of the three artifacts, which match the committed files, and the saved predictions reproduce from them. Logs and file times show the order (CV, train, test). Everything was committed together afterwards, so this rests on those records, not on an earlier commit. |
| Is the survey design used? | Weighted metrics are a sensitivity only, plus a PSU-cluster bootstrap on the test set. This is not a full design-based validation. |
| Is the USPSTF comparison fair? | It is a proxy (age 50–80 and ever smoked). NHIS lacks pack-years and quit years, so it is not real eligibility. We compare at matched recall and matched workload only. |
| Is it deployed? | It is a Dockerized research inference service with tests: an engineering demonstration, not a clinical deployment. |

Do not say: "predicts lung cancer", "early detection works", "XGBoost/BRF is best", "95% accurate", or
"pre-diagnosis features".
