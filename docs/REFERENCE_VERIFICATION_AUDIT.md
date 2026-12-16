# Reference verification audit

Date: 2026-12-15. Scope: all 30 entries in `docs/report/references.bib` and every `\cite` in `docs/report/main.tex`
and `docs/report/sections/*.tex`.

## Method

- **Cross-reference check.** A script extracted every `\cite`, `\citep` and `\citet` key. All 27 cited keys have an
  entry. Three entries are never cited (`cawley2010`, `collins2015`, `varma2006`). BibTeX leaves them out of the
  PDF, so they are harmless but should be removed or cited.
- **DOI entries (21).** Each DOI was resolved through the Crossref REST API (`api.crossref.org/works/<doi>`). Title,
  authors, venue, volume, issue, pages and year were compared field by field with the bib entry.
- **No-DOI journal articles.** `pedregosa2011` and `cawley2010` were checked on their JMLR pages: title, volume,
  issue and first page. `lemaitre2017` was checked on its JMLR page, also in the earlier pass.
- **Government sources, data and software.** Official pages: NCBI Bookshelf / CDC Stacks and PubMed for the Surgeon
  General report; data.cdc.gov for BRFSS; aqs.epa.gov for EPA AirData; the CDC download URL used by
  `scripts/download_data.py` and the CDC product page for USCS; fastapi.tiangolo.com. cdc.gov refuses automated
  requests (HTTP 403), so CDC page content was confirmed through search results and the project's own download
  records.
- **Claim support.** For the substantive claims in the introduction, the cited source's PubMed abstract was read
  (E-utilities). Method citations were checked against the source's known subject. Each is used only for "this method
  exists / is defined as" statements.

DOIs were not invented or replaced. One entry was corrected (`uscs`). Co-citations were added where the original
citation's abstract does not state the claim.

## Results

| Reference (key) | Metadata verified | DOI verified | Claim supported | Action |
| --- | --- | --- | --- | --- |
| NCHS, NHIS 2019–2023 public-use files (`nhis2019`) | yes: the data actually used (CDC FTP paths in `scripts/download_data.py`, checked against `data/raw/nhis/SHA256SUMS`) | n/a (dataset) | yes: data source and survey design | none |
| Krist et al., USPSTF lung-cancer screening, JAMA 325(10):962–970, 2021 (`uspstf2021`) | yes (Crossref; group author USPSTF, Krist first named) | yes 10.1001/jama.2021.1117 | yes: abstract states age 50–80, 20 pack-years, quit < 15 years; "leading cause of cancer death in the US"; "most important risk factor … is smoking. Increasing age is also a risk factor" | added as co-citation for two introduction sentences |
| Pedregosa et al., Scikit-learn, JMLR 12:2825–2830, 2011 (`pedregosa2011`) | yes (JMLR page: title, v12, (85):2825) | none exists | yes (software used) | none |
| Chen & Guestrin, XGBoost, KDD 2016, 785–794 (`chen2016`) | yes | yes 10.1145/2939672.2939785 | yes (method used) | none |
| Saito & Rehmsmeier, PLoS ONE 10(3):e0118432, 2015 (`saito2015`) | yes | yes 10.1371/journal.pone.0118432 | yes: PR curve and AP for imbalanced data | none |
| Van Calster et al., Calibration: the Achilles heel…, BMC Med 17:230, 2019 (`vancalster2019`) | yes (Crossref lists 6 authors; the 6th is the STRATOS topic group) | yes 10.1186/s12916-019-1466-7 | yes: calibration intercept/slope definitions | none |
| Steyerberg et al., Epidemiology 21(1):128–138, 2010 (`steyerberg2010`) | yes | yes 10.1097/EDE.0b013e3181c30fb2 | yes: Brier and log-loss as performance measures | none |
| Collins et al., TRIPOD, Ann Intern Med 162(1):55–63, 2015 (`collins2015`) | yes | yes 10.7326/M14-0697 | not cited | remove or cite (TRIPOD+AI 2024 is the one used) |
| Varma & Simon, BMC Bioinformatics 7:91, 2006 (`varma2006`) | yes | yes 10.1186/1471-2105-7-91 | not cited | remove, or cite for nested CV |
| Cawley & Talbot, JMLR 11:2079–2107, 2010 (`cawley2010`) | yes (JMLR page: title, v11, (70):2079) | none exists | not cited | remove, or cite for nested CV |
| Nadeau & Bengio, Mach Learn 52(3):239–281, 2003 (`nadeau2003`) | yes | yes 10.1023/A:1024068626366 | yes: corrected resampled t-test used for paired CV comparisons | none |
| Mitchell et al., Model Cards, FAT* 2019, 220–229 (`mitchell2019`) | yes | yes 10.1145/3287560.3287596 | yes (model card format) | none |
| van den Goorbergh et al., JAMIA 29(9):1525–1534, 2022 (`vandengoorbergh2022`) | yes | yes 10.1093/jamia/ocac093 | yes: abstract states that resampling/SMOTE strongly overestimate minority-class probability and that shifting the threshold gives similar results | none |
| Siegel et al., Cancer statistics 2024, CA Cancer J Clin 74(1):12–49 (`siegel2024`) | yes | yes 10.3322/caac.21820 | **partly checked**: the abstract does not state the lung-cancer mortality ranking. The full text (not read here) is the usual source for it | co-cited with `uspstf2021`, whose abstract states it |
| US DHHS, The Health Consequences of Smoking—50 Years of Progress, 2014 (`usdhhs2014`) | yes (PubMed 24455788; NCBI Bookshelf NBK294310; CDC, Atlanta, 2014) | none exists (book, NBK id) | **partly checked**: the abstract describes the burden of disease caused by smoking but does not name lung cancer. The report's chapters were not readable automatically | co-cited with `uspstf2021` for "smoking is its dominant cause"; the other two uses (EDA, discussion) are general background |
| Tammemägi et al., NEJM 368(8):728–736, 2013 (`tammemagi2013`) | yes | yes 10.1056/NEJMoa1211776 | yes: abstract describes the PLCOm2012 model built on PLCO trial data, with risk of a diagnosis during follow-up (prospective) | none |
| EPA AirData annual concentration files (`epaairdata`) | yes (page live; `annual_conc_by_monitor_YYYY.zip`) | n/a | yes (midterm data source) | none |
| CDC BRFSS prevalence data (`brfss`) | yes (data.cdc.gov dataset `dttw-5yxu`) | n/a | yes (midterm data source) | none |
| U.S. Cancer Statistics Data Visualizations Tool (`uscs`) | yes after correction (DHHS/CDC/NCI; file `USCS-1999-2023-ASCII.zip`, released June 2026) | n/a | yes (midterm data source) | **corrected** 2026-12-15 (previous title/author did not name the product) |
| Lumley, Complex Surveys, Wiley 2010 (`lumley2010`) | yes | yes 10.1002/9780470580066 | yes: design-based analysis (cited for what the project does *not* do) | none |
| Hosmer, Lemeshow & Sturdivant, Applied Logistic Regression, 3rd ed., Wiley 2013 (`hosmer2013`) | yes | yes 10.1002/9781118548387 | yes (method) | none |
| Harrell, Regression Modeling Strategies, 2nd ed., Springer 2015 (`harrell2015`) | yes | yes 10.1007/978-3-319-19425-7 | yes: restricted cubic splines and knot placement | none |
| Breiman, Random forests, Mach Learn 45(1):5–32, 2001 (`breiman2001`) | yes | yes 10.1023/A:1010933404324 | yes (method) | none |
| Lemaître et al., Imbalanced-learn, JMLR 18(17):1–5, 2017 (`lemaitre2017`) | yes (JMLR page) | none exists | yes (library for resampling) | none |
| Niculescu-Mizil & Caruana, ICML 2005, 625–632 (`niculescu2005`) | yes | yes 10.1145/1102351.1102430 | yes: sigmoid/isotonic recalibration | none |
| Chawla et al., SMOTE, JAIR 16:321–357, 2002 (`chawla2002`) | yes | yes 10.1613/jair.953 | yes (method named; not run) | none |
| Davis & Goadrich, ICML 2006, 233–240 (`davis2006`) | yes | yes 10.1145/1143844.1143874 | yes: PR vs ROC curves | none |
| Wilson, JASA 22(158):209–212, 1927 (`wilson1927`) | yes | yes 10.1080/01621459.1927.10502953 | yes: Wilson score interval | none |
| Collins et al., TRIPOD+AI, BMJ 385:e078378, 2024 (`collins2024`) | yes | yes 10.1136/bmj-2023-078378 | yes (reporting checklist) | none |
| Ramírez, FastAPI (`fastapi`) | yes (official site live) | n/a (software) | yes (framework used) | none |

## Summary

- 30 of 30 entries: metadata verified against an authoritative source. 21 DOIs resolve to exactly the cited work.
  No DOI was missing where one exists. Pedregosa 2011, Cawley 2010 and Lemaître 2017 (JMLR) and the Surgeon General
  report have none.
- 1 correction: `uscs`, in the earlier pass on 2026-12-15.
- 2 claims rested on sources whose abstracts do not state them (`siegel2024`, `usdhhs2014` in the introduction). Both
  now also cite `uspstf2021`, whose abstract states them. A reader with library access should confirm the passages in
  the Siegel full text and the Surgeon General report. Until then, those two citations support the general context
  only.
- 3 uncited entries remain in the file (`collins2015`, `varma2006`, `cawley2010`). They do not appear in the PDF.
  Left in place, because removing bibliography entries is an editorial choice for the authors.
- In-text and bibliography consistency: every citation resolves. The build reports 0 undefined citations.
