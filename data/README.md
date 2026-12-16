# data/

| Folder | Contents | How it is produced |
|---|---|---|
| `raw/nhis/` | NHIS adult public-use files `adult19csv.zip` … `adult23csv.zip`, plus `adultpart20csv.zip` and `adultlong20csv.zip` (2020 partial-sample weights and the list of 2019 adults re-interviewed in 2020) | `python scripts/download_data.py nhis` (downloads only missing files, checks zip CRCs and compares with `SHA256SUMS`; never overwrites). By hand: <https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Datasets/NHIS/>, the two 2020 extra files are in `2020/` |
| `raw/epa`, `raw/brfss`, `raw/uscs` | regional sources (midterm EDA only; **not used by the final models**) | `scripts/download_data.py`, `scripts/build_regional_data.py` |
| `clean/` | midterm clean file (`nhis_lung_cancer_clean.csv`, readable answers) and model-ready file (holds the fixed train/test labels) | `python run_all.py` |
| `processed/` | `cohort.csv.gz`: the corrected modelling cohort (one row per participant, survey design, diagnosis timing); `cohort_summary.json` | `python -m lung_cancer_pipeline build-cohort` (asserts 139,527 / 570; train 111,565 / 459; test 27,962 / 111) |

The NHIS files are public-use data published by NCHS. No restricted data are used. The Docker image contains no data.

`clean/nhis_lung_cancer_model_ready_scaled.csv` was scaled with statistics from the pre-correction training rows and
is **not** used by any model. Do not use it for modelling: it would leak scaling statistics across folds
(audit L4).
