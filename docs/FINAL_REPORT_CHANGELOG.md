# Final report changelog

## Published edition of 2026-12-21 (compiled on Overleaf; 49 pages)

`project_research_report.pdf` is now the final edition submitted for the course. The team compiled it on Overleaf
from the 2026-12-20 source revision below. It was published as received, without changes.

- **The repo source differs from the PDF.** Edits made on Overleaf were not copied back into `docs/report/`. The
  visible difference is wording: the PDF says "the final model" where the source says `final_v1`, and "fixed"
  where the source says "frozen". The PDF is authoritative; rebuilding the source will not reproduce it word for
  word.
- **Known wording slips in the published PDF, kept as submitted:**
  - p. 23: "The saved the final model evidence".
  - p. 24: a sentence starting with lower-case "the final model".
  - p. 25, Fig. 14 caption: "the saved the final model evidence".
  - p. 26: "The recorded the final model test-suite run".
  - p. 9: a missing closing quote after "LR, reduced.".
  - p. 11: the heading §6.2 has no text, because its table moved to the next page.
- **Numbers:** none changed. `final_v1`, its threshold and every result are as in the 2026-12-20 revision.

## Revision of 2026-12-20 (website section and screenshots; compiled 2026-12-21, see above)

The 49-page edition it replaces (PDF and sources) is preserved in `docs/report/archive/edition_2026-12-15c/`.
final_v1, its threshold, its test results and every generated number and table are unchanged; only §9 changed.

- **§9 intro and Fig. 13:** the website now has a dashboard and a documentation page; the architecture node lists
  all nine sections.
- **§9.1 (new paragraph):** plain HTML/CSS/JavaScript with no build step; three.js and GSAP bundled in `web/vendor/`;
  the dashboard's 3D lung is procedural and decorative (no data); animations off under reduced motion.
- **§9.2:** new items "Dashboard" and "Documentation"; "Performance dashboard" renamed "Performance page".
- **§9.3 (new) "The website in use":** five figures (14–18) of the running application, captured on 2026-12-20 with
  synthetic files from `examples/demo/` only (dashboard; threshold explorer; prediction and document review; batch
  scoring; experiment report and model registry). Every value in the text and captions was read from the pages at
  capture time; the threshold-explorer values equal Table `tab:rare-sweep`. Images: `docs/report/figures/web_*`.
- **§9 Limits:** the website's workflows are covered by API tests, not by an automated browser test suite.
- **Build status:** `build.py` cannot run in this checkout (`data/processed/` is absent) and the local MiKTeX lacks
  packages the preamble needs (geometry, caption, natbib, cleveref, fancyhdr, titlesec and others). No packages were
  to be installed, so `project_research_report.pdf` is still the 2026-12-15 edition. A preview built in a scratch
  copy with stand-ins for the missing packages had no undefined references, citations or number keys; it is not a
  publishable PDF. Rebuild with pdfLaTeX + BibTeX (`main.tex`) where the packages are available, inspect §9, then
  replace the published PDF.

## Revision of 2026-12-15 (handoff audit; 49 pages)

The 48-page edition it replaces is preserved byte-identical in `docs/report/archive/edition_2026-12-15b/`.
Reasons and evidence: `docs/FINAL_HANDOFF_AUDIT.md`. final_v1, its threshold and its test results are unchanged; the
new numbers come from training rows only (`results/subgroup_uncertainty_v1/`, no model fitted).

- **§8.5 income:** the five repetitions re-use the same 122 high-income cases, so their agreement is not evidence
  that the gap is "not a small-sample artefact"; the text now gives the PSU-cluster bootstrap, weighted and
  Bonferroni-adjusted intervals (all exclude zero) and says "consistent with", not "stable".
- **§8.5 never-smokers:** Wilson interval added; "a low score never rules out disease".
- **§8.5 race/ethnicity:** categories not merged; results exploratory and unweighted.
- **§8.4:** permutation importance described as predictive reliance, never causal.
- **§7.2:** new paragraph "How much weight the age pattern bears" (14 cases under 50; PSU and weighted intervals).
- **§9.3, App. J:** Docker re-run on 2026-12-15 (11/11 with `docker run` and with `docker compose`); tests now read
  from `results/handoff_audit/pytest.xml` (140 passed, 1 skipped).
- **§10.5, §11.1:** subgroup text from macros; post hoc analyses listed.
- **§1.1:** two introductory claims now co-cite `uspstf2021`, whose abstract states them.
- **App. A:** item 8, "Income recall gap".
- **Checks:** 49 pages; no undefined references, citations or number keys; no overfull boxes; the 13 pages with changed
  text (1, 16, 22–25, 27–31, 32, 45 in printed numbering) were rendered at 70 dpi and inspected before
  `project_research_report.pdf` was replaced (`cmp` identical to `main.pdf`).

## Revision of 2026-12-15 (research-quality audit; 48 pages)

The first 2026-12-15 edition (44 pages) is preserved byte-identical in `docs/report/archive/edition_2026-12-15/`
with its sources. Reasons and evidence: `docs/FINAL_RESEARCH_QUALITY_AUDIT.md`. final_v1, its threshold and its test
results are unchanged; every new number is from training rows (`results/experimental_v4/`) or the results registry.

- **New:** Figure 7 (calibration within age bands); Table 22 (income decisions with TP/FN, specificity, ROC-AUC,
  repetition range and fold IQR); Table 25 (master experiment table from `results/registry/`); Table 29 (age-band
  calibration under five band schemes).
- **§7.2 Calibration:** persistence over repetitions, band boundaries and other saved models; age-band indicator
  experiment (not adopted); conclusion reworded: the miscalibration remains, flexible age terms reduce it without
  improving log-loss, the cause is not established.
- **§8.4, §8.5:** importance stability over 25 folds; income gap with Newcombe interval, 24/25 folds, strata and
  threshold sensitivity; never-smoking cases (2 of 83 flagged).
- **§5.5, §5.6:** why recall alone is not an objective; what the survey weights do and do not support.
- **§10.5** renamed "Subgroup differences" (descriptive; no fairness claim); §10.4 E1 range read from the registry.
- **§11, §12, App. A (items 2, 3, 5), App. H, App. J** updated accordingly.
- **Build:** `build.py` gained `registry()` (registry macros, three tables, nine cross-checks against directly read
  values) and `write_numbers()`; test evidence now read from `results/final_research_quality_audit/pytest.xml`
  (126 passed, 1 skipped).
- **Checks:** 48 pages; no undefined references, citations or number keys; no overfull boxes > 2 pt; every page
  rendered and inspected before `project_research_report.pdf` was replaced.
- **References:** all 17 entries added in the previous audit checked against Crossref or the source page; `uscs`
  corrected to the U.S. Cancer Statistics Data Visualizations Tool (DHHS/CDC/NCI, data file
  `USCS-1999-2023-ASCII.zip`). Reference pages re-rendered and inspected; PDF re-published (48 pages).

## Edition 2026-12-15

The previous edition (2026-12-06: PDF, sources, `main.tex`, `build.py`, `references.bib`) is preserved in
`docs/report/archive/edition_2026-12-06/`. The reasons for each correction are in `docs/FINAL_REPORT_AUDIT.md`.
Nothing in this edition changes the cohort, `final_v1`, its thresholds or its test results.

## Report (`docs/report/`)

- **Rewritten as a single paper** with the structure: Abstract; 1 Introduction; 2 Data sources and study population;
  3 Data preparation and feature engineering; 4 Exploratory analysis; 5 Machine-learning methodology; 6 Rare-event
  classification results; 7 Final model evaluation; 8 Feature and subgroup analysis; 9 Website and system
  implementation; 10 Discussion; 11 Limitations and future work; 12 Conclusion; References; Appendices A–J
  (corrections, feature definitions, configuration, E1–E3 history, extra CV results, extra figures, coefficients,
  model card, TRIPOD+AI summary, reproducibility). The old sections `01_executive_summary` … `13_conclusion` were
  replaced (archived copies kept).
- **Claims corrected:** spline/linear-age attribution; E1–E3 performance range; probability-inflation factor;
  regional result; re-interview count; feature counts; test no-skill reference; "pre-registered" and "validated
  application" wording; midterm odds ratio attribution; E1 variant count (audit §3).
- **New content (all training rows, or saved outputs):** structured abstract; framings table (early detection vs
  risk prediction vs cross-sectional identification); cohort-flow diagram; training-cohort odds ratios with
  Mantel–Haenszel adjustment; validation-workflow diagram; Nadeau–Bengio corrected intervals for final_v1's paired CV
  comparisons; specification checks (age × smoking, year, region, region × year); income-recall stability;
  application-architecture diagram; TRIPOD+AI mapping.
- **Bibliography:** 17 entries added (cancer statistics, Surgeon General report, PLCOm2012, data sources, survey
  analysis, logistic regression, splines, random forests, imbalanced-learn, calibration, SMOTE, PR vs ROC, Wilson
  interval, TRIPOD+AI, FastAPI). They were entered from standard bibliographic details and were **not**
  checked online during this audit; confirm the DOIs before submission.
- **Typography and layout:** XCharter text, Roboto headings, Inconsolata code; key-message boxes; source lines under
  generated tables; tables fitted to the text width; float barriers per section; ragged table columns; compact table
  of contents.
- **`build.py`:** reads the experimental_v3 outputs and both test-suite records; new number keys and tables
  (`tab-v3-spec`, `tab-nb-final`, `tab-or-train`); readable strategy and operating-point names; minus signs typeset
  correctly; refuses a stale cohort summary; **no longer overwrites `project_research_report.pdf`** unless run with
  `--publish`.
- **Figures:** rare-event figures redrawn from saved CSVs with readable sizes, labels and axes; appendix CV figures
  shown full width; two figure captions corrected to state their data (midterm regional figure; training-row
  missingness).

## Analyses and code

- `scripts/experimental_v3.py`, `results/experimental_v3/` (new): training-only follow-up; nothing adopted.
- `tests/test_experimental_v3.py` (new): interaction term and corrected-interval checks.
- `scripts/rare_event_study.py`: readable labels, log–log calibration plot, `--figures-only` mode, figure sizing.
- `data/processed/cohort_summary.json`: regenerated with the current rule (undetermined timing 10 / 20); old copy kept.

## Supporting documents and website

- `README.md`, `docs/model_card.md`, `docs/DEMO_GUIDE.md`, `docs/methodology.md`: spline result restated as "cause
  not established".
- `docs/FINAL_ENGINEERING_REPORT.md`: dated erratum note; original text kept.
- `api/main.py`, `web/app.js`: limitations found after the freeze (age-band calibration, income recall) are shown
  on the website, separately from the frozen manifest, which is unchanged. `tests/test_platform.py` asserts this.

## Verification

- Test suite: 94 passed, 1 skipped (`results/final_report_audit/pytest.xml`).
- `scripts/verify_report_numbers.py`: 14/14.
- PDF: 44 pages, no undefined references, citations or number keys, no overfull boxes; every page inspected.
