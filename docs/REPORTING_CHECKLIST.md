# Reporting checklist: TRIPOD+AI (and PROBAST notes)

Companion to [docs/report/project_research_report.pdf](report/project_research_report.pdf) (run final_v1). §
numbers are report sections. Assessed 2026-12-04 from the report source (`docs/report/sections/*.tex`) and the
repository. The report itself was not changed.

> **Note (2026-12-15).** The § numbers below refer to the 2026-12-06 edition, now in `docs/report/archive/`. The
> rewritten 2026-12-15 edition has its own TRIPOD+AI mapping in Appendix I.

**Status:** **R** = reported; **P** = partly reported (what is missing is named); **NR** = not reported;
**NA** = not applicable. Unknown study facts are marked NR, never filled in.

**Study type under TRIPOD+AI:** development, with internal validation (repeated grouped CV) and one held-out split of
the same survey ("D;E" items apply to both). There is no external validation. TRIPOD+AI is written for clinical
prediction models. This project is explicitly **not** one: it is cross-sectional identification of a self-reported
lifetime history. The checklist is used as a transparency standard, not as a claim that the model is ready for care.

**Source checklist:** TRIPOD+AI checklist, version 11-January-2024, from tripod-statement.org; item wording paraphrased.
Collins GS, Moons KGM, Dhiman P, et al. TRIPOD+AI statement: updated guidance for reporting clinical prediction
models that use regression or machine learning methods. *BMJ* 2024;385:e078378. doi:10.1136/bmj-2023-078378.

| Item | Topic | Status | Where / what is missing |
| --- | --- | --- | --- |
| 1 | Title: development/evaluation, population, outcome | P | Title page names the population (adults, NHIS 2019–2023) and the outcome (reported lung-cancer history), but does not say "development and internal validation of a prediction model" |
| 2 | Abstract (TRIPOD+AI for Abstracts) | P | §1 is an executive summary, not a structured abstract; the abstract checklist was not applied |
| 3a | Healthcare context, rationale, existing models | P | §2 (three framings), §7. Existing lung-cancer risk models (e.g. PLCOm2012) are not reviewed |
| 3b | Target population, intended purpose and users | R | §2, §11 (intended use: research and teaching; out of scope: any clinical use) |
| 3c | Known health inequalities | P | §11 "potential biases" (access to diagnosis, survival); no literature summary |
| 4 | Objectives (development and/or validation) | R | §2 research question |
| 5a | Data sources, rationale, representativeness | R | §3.1, §3.5 (complex survey; unweighted sample vs population) |
| 5b | Dates of data collection | R | §3.1 (interview years 2019–2023); no follow-up (cross-sectional) |
| 6a | Setting, number and location of centres | R | §3.1: US general-population household survey (not centre-based) |
| 6b | Eligibility criteria | R | §3.2–3.3 (sample adults; unknown target codes removed; re-interviews removed) |
| 6c | Treatments received | NA | Not available in the data; not modelled |
| 7 | Data preparation and quality checks, across groups | P | §3, §4.2, §5 (cleaning, `Unknown` category, count assertions). Not stated whether quality was similar across sociodemographic groups |
| 8a | Outcome definition, time horizon, assessment, consistency across groups | R | §3.2, §3.8: self-reported lifetime history; no time horizon (prevalent); consistency across groups not assessable |
| 8b | Qualifications of outcome assessors | NA | Self-report by respondents to trained interviewers; no adjudication |
| 8c | Blinding of outcome assessment | NA | Self-reported in the same interview as the predictors |
| 9a | Choice of initial predictors, pre-selection | R | §4, §8.1 (midterm feature work; reduced vs full set by reverse-causation risk; regional variables excluded, §4.4) |
| 9b | Predictor definitions, how and when measured | R | Appendix A, §8.1: all self-reported at interview, often after the diagnosis |
| 9c | Subjective predictor measurement | P | Self-rated health is subjective (full set only); no assessor details apply |
| 10 | Sample size justification | NR | Sizes are reported (§3.3, 111,565 / 459 training; 27,962 / 111 test), but no sample-size calculation or justification (e.g. Riley et al. criteria) |
| 11 | Missing data handling | R | §4.2, §8.3: explicit `Unknown` category, median age imputation inside folds; reasons for omission given |
| 12a | How data were used and partitioned | R | §5.1, §8.4: train/test split, repeated grouped nested CV, single test use |
| 12b | Predictor handling (functional form, scaling) | R | §8.3: linear age, one-hot, standardisation. The age-band follow-up (spline) is in `results/experimental_v2/` |
| 12c | Model type, rationale, building steps, tuning, internal validation | R | §8.2–8.6, Appendix B–C |
| 12d | Heterogeneity across clusters | P | PSU-cluster bootstrap on test (§9.10); heterogeneity across survey years or regions not examined |
| 12e | Performance measures and rationale; model comparison | R | §8.8, §10 (ranking, calibration and operating points kept separate) |
| 12f | Model updating (recalibration) | NA | None done. A protocol is proposed in [TEMPORAL_VALIDATION_PROTOCOL.md](TEMPORAL_VALIDATION_PROTOCOL.md) |
| 12g | How predictions were calculated for evaluation | R | §12: one pipeline object; skops artifact; API |
| 13 | Class imbalance methods | R | §7.5: none used (unweighted); threshold chosen instead; E1 weighting results |
| 14 | Fairness approaches | P | No fairness method applied. Subgroup calibration: age band (§9.3, post hoc); sex and race/ethnicity in `results/experimental_v2/` (exploratory, unweighted) |
| 15 | Model output, classification threshold rationale | R | §8.6, Appendix D: probability + flag at the training recall-0.60 threshold |
| 16 | Differences between development and evaluation data | R | §3.3, §5.2: same survey, random split; the midterm descriptive look at test rows is disclosed |
| 17 | Ethics approval / consent | NR | Not stated. Secondary analysis of anonymised public-use NHIS files; NCHS obtained consent and ethics approval for the survey itself. Whether a local ethics waiver applies is the institution's decision |
| 18a | Funding | NR | Not stated (course project; no funding known) |
| 18b | Conflicts of interest | NR | Not stated |
| 18c | Protocol | P | No pre-registered protocol. Pre-specification is documented in `docs/PHASE_B_PLAN.md` and §5.4 (post hoc decisions) |
| 18d | Registration | NR | Not registered |
| 18e | Data availability | R | Public NHIS files; [REPRODUCIBILITY.md](REPRODUCIBILITY.md) §2 |
| 18f | Code availability | R | This repository |
| 19 | Patient and public involvement | NR | Not stated (none known) |
| 20a | Participant flow, with/without outcome | R | §3.3 cohort-flow figure |
| 20b | Characteristics, missing data, differences across groups | R | §3–4, midterm EDA tables |
| 20c | Evaluation vs development predictor distributions | P | Same-survey random split; no side-by-side table in the final report |
| 21 | Participants and events per analysis | R | §9 tables (fold n/cases), §9.10 (test), recent-diagnosis cohort §9.7 |
| 22 | Full model specification | R | Appendix E coefficients; artifact + manifest in `models/final_v1/` |
| 23a | Performance with CIs, including key subgroups | P | CIs on test (§9.10); CV uses SD and range. Subgroups: age band (§9.3). Sex and race/ethnicity only in `results/experimental_v2/` |
| 23b | Heterogeneity across clusters | NA | Not examined |
| 24 | Model updating results | NA | None |
| 25 | Interpretation, including fairness | R | §7, §15; fairness discussed as limitation (§11) and subgroup analysis (§13.7) |
| 26 | Limitations | R | §3.8, §7, §11 (survivor bias, reverse causation, self-report, internal validation only, sample scale) |
| 27a | Handling poor or unavailable inputs in use | R | §12 / API: `Unknown` and `null` accepted; invalid values rejected (422) |
| 27b | User interaction and expertise | P | API/demo usage documented; the model is not for users who make decisions, so no user-expertise requirement is stated |
| 27c | Next steps: applicability and generalisability | R | §15; temporal validation protocol (NHIS 2024–2025) |

## Gaps a future write-up should close

1. Items 10 and 17–19: sample-size reasoning, an ethics statement, a funding/conflicts statement and a PPI statement.
   These are statements the team must write, not analyses.
2. Items 1–2: say "development and internal validation" in the title, and add a structured abstract.
3. Items 14 and 23a: move the subgroup table into the report, with the caveat that near-1 O/E for model inputs is
   mechanical.
4. Item 3a: position against existing risk models, and say explicitly why they answer a different question
   (incidence, not prevalence).

## PROBAST notes (risk of bias)

PROBAST (Wolff RF, Moons KGM, Riley RD, et al. PROBAST: a tool to assess the risk of bias and applicability of
prediction model studies. *Ann Intern Med* 2019;170:51–58. doi:10.7326/M18-1376) rates four domains. PROBAST+AI
(Moons KGM, et al. *BMJ* 2025;388:e082505) updates it for AI and regression models. *Neither citation could be
re-opened online in this session: the publisher pages blocked automated access. Check both before citing.*

| Domain | Likely judgement | Main reason |
| --- | --- | --- |
| Participants | High concern for the clinical question; low for the stated cross-sectional one | Survivors in a household survey: excludes people who died or are institutionalised |
| Predictors | High (reverse causation) | Predictors measured at interview, usually after the diagnosis; mitigated, not removed, by the reduced set |
| Outcome | Some concerns | Self-reported, possibly misclassified; prevalent lifetime history, not incident disease |
| Analysis | Low to some concerns | Grouped nested CV, single test use, calibration reported, no tuning on test. The survey design is not fully used (weighted metrics are a sensitivity only). 459 training events for 39 one-hot model columns, about 12 events per column |

**Applicability:** high concern for any screening or clinical population; the model is not intended for one.
