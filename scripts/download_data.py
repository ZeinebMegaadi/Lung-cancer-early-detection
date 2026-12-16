"""
Step 0 - Download every raw dataset into data/raw/.

    python scripts/download_data.py            all four sources
    python scripts/download_data.py nhis       only what the final pipeline needs (build-cohort)

Sources (all free, public US government data, downloaded from the agencies' own servers only):
  1. NHIS 2019-2023 adult files + the 2020 linkage files (CDC/NCHS FTP)  -> data/raw/nhis/   about 22 MB
  2. EPA annual air-pollution summaries 2019-2023 (EPA AirData)          -> data/raw/epa/    about 22 MB
  3. BRFSS smoking prevalence by state (CDC data portal)                 -> data/raw/brfss/  < 1 MB
  4. US Cancer Statistics, lung cancer by state (CDC)                    -> data/raw/uscs/   about 2 MB kept
     (the full USCS archive is downloaded temporarily and deleted once the lung rows are extracted)
Sources 2-4 are used by the midterm EDA only.

Safety: an existing file is never overwritten or deleted. A download is written to <name>.part and renamed only when
complete and, for a zip, when every member's CRC checks, so an interrupted run never leaves a file that looks valid.
NHIS zips are compared with data/raw/nhis/SHA256SUMS (the files the cohort was built from); a difference is reported,
not "fixed": NCHS occasionally re-releases files, and the cohort's count assertions will say whether it matters.
Big files are reduced to the rows we need, so every file stays under GitHub's 100 MB limit.
"""

import hashlib
import io
import shutil
import sys
import urllib.parse
import urllib.request
import zipfile

import pandas as pd
from common import RAW, ROOT, YEARS

HEADERS = {"User-Agent": "research-data-download"}
NHIS_SUMS = RAW / "nhis" / "SHA256SUMS"


def check_zip(path):
    """Raise SystemExit unless path is a readable zip whose members all pass their CRC check."""
    try:
        with zipfile.ZipFile(path) as z:
            bad = z.testzip()
    except zipfile.BadZipFile as e:
        raise SystemExit(f"  {path.relative_to(ROOT)} is not a valid zip ({e}); move it aside and re-run") from e
    if bad:
        raise SystemExit(f"  {path.relative_to(ROOT)}: member {bad} fails its CRC check; move it aside and re-run")


def download(url, dest):
    """Download url to dest. Skips (after an integrity check) a file that is already there; never overwrites."""
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        if dest.suffix == ".zip":
            check_zip(dest)
        print(f"  already here: {dest.relative_to(ROOT)}")
        return dest
    part = dest.with_name(dest.name + ".part")
    print(f"  downloading {url}")
    try:
        req = urllib.request.Request(url, headers=HEADERS)
        with urllib.request.urlopen(req, timeout=300) as r, open(part, "wb") as f:
            shutil.copyfileobj(r, f)
    except OSError as e:  # URLError, HTTPError, timeouts, disk errors
        part.unlink(missing_ok=True)
        raise SystemExit(
            f"  could not download {url}: {e}\n  The source may be down or moved; check the agency's "
            "page and re-run (files already downloaded are kept)."
        ) from e
    if dest.suffix == ".zip":
        check_zip(part)
    part.replace(dest)
    print(f"  saved {dest.relative_to(ROOT)} ({dest.stat().st_size / 1e6:.1f} MB)")
    return dest


# 1. NHIS ------------------------------------------------------------------
def download_nhis():
    print("1. NHIS adult files")
    base = "https://ftp.cdc.gov/pub/Health_Statistics/NCHS/Datasets/NHIS"
    files = [(y, f"adult{str(y)[-2:]}csv.zip") for y in YEARS]
    # 2020 linkage files: weights for the 2020 sample and the 2019->2020 re-interview link (data.raw_design)
    files += [(2020, "adultpart20csv.zip"), (2020, "adultlong20csv.zip")]
    for y, name in files:
        download(f"{base}/{y}/{name}", RAW / "nhis" / name)
    expected = dict(line.split()[::-1] for line in NHIS_SUMS.read_text().splitlines() if line.strip())
    for _, name in files:
        got = hashlib.sha256((RAW / "nhis" / name).read_bytes()).hexdigest()
        print(
            f"  {name}: {'SHA-256 matches' if expected.get(name) == got else 'SHA-256 DIFFERS from'} "
            f"{NHIS_SUMS.relative_to(ROOT)}"
        )


# 2. EPA air quality ---------------------------------------------------------
def download_epa():
    print("\n2. EPA annual concentration by monitor")
    for y in YEARS:
        download(
            f"https://aqs.epa.gov/aqsweb/airdata/annual_conc_by_monitor_{y}.zip",
            RAW / "epa" / f"annual_conc_by_monitor_{y}.zip",
        )


# 3. BRFSS smoking prevalence --------------------------------------------------
def download_brfss():
    print("\n3. BRFSS current-smoker prevalence by state")
    brfss_out = RAW / "brfss" / "brfss_current_smoker_by_state_2019_2023.csv"
    if not brfss_out.exists():
        brfss_out.parent.mkdir(parents=True, exist_ok=True)
        # Ask the CDC API for only the rows we need (small file)
        where = "topic like '%Smoker Status%' AND break_out='Overall' AND year between '2019' and '2023'"
        url = "https://data.cdc.gov/resource/dttw-5yxu.csv?$limit=50000&$where=" + urllib.parse.quote(where)
        try:
            req = urllib.request.Request(url, headers=HEADERS)
            with urllib.request.urlopen(req, timeout=300) as r:
                df = pd.read_csv(io.BytesIO(r.read()))
            if df.empty:
                raise ValueError("API returned no rows")
        except Exception as e:  # fallback: full export, then keep only smoking rows
            print(f"  filtered API failed ({e}); downloading the full file instead")
            full = download(
                "https://data.cdc.gov/api/views/dttw-5yxu/rows.csv?accessType=DOWNLOAD",
                RAW / "brfss" / "_full_brfss_prevalence.csv",
            )
            df = pd.read_csv(full, low_memory=False)
            df.columns = df.columns.str.lower()
            df = df[
                df["topic"].astype(str).str.contains("Smoker Status", case=False)
                & (df["break_out"].astype(str).str.lower() == "overall")
                & df["year"].between(2019, 2023)
            ]
            full.unlink()
        df.to_csv(brfss_out, index=False)
        print(f"  saved {brfss_out.relative_to(ROOT)} ({len(df):,} rows)")
    else:
        print(f"  already here: {brfss_out.relative_to(ROOT)}")


# 4. US Cancer Statistics (lung cancer incidence) -------------------------------
def download_uscs():
    print("\n4. US Cancer Statistics - lung cancer incidence by state")
    uscs_out = RAW / "uscs" / "uscs_lung_incidence_by_area.csv"
    if not uscs_out.exists():
        z = download("https://www.cdc.gov/cancer/uscs/USCS-1999-2023-ASCII.zip", RAW / "uscs" / "_uscs.zip")
        with zipfile.ZipFile(z) as zf:
            name = [n for n in zf.namelist() if n.upper().endswith("BYAREA.TXT")][0]
            with zf.open(name) as f:
                df = pd.read_csv(f, sep="|", dtype=str, encoding="latin-1")
        df.columns = df.columns.str.upper()
        df = df[df["SITE"].str.contains("Lung", case=False, na=False) & (df["EVENT_TYPE"].str.lower() == "incidence")]
        df.to_csv(uscs_out, index=False)
        z.unlink()  # the full zip is large; keep only the lung rows
        print(f"  saved {uscs_out.relative_to(ROOT)} ({len(df):,} rows)")
    else:
        print(f"  already here: {uscs_out.relative_to(ROOT)}")


def main():
    steps = {"nhis": download_nhis, "epa": download_epa, "brfss": download_brfss, "uscs": download_uscs}
    chosen = sys.argv[1:] or list(steps)
    unknown = set(chosen) - set(steps)
    if unknown:
        raise SystemExit(f"unknown source(s) {sorted(unknown)}; choose from {list(steps)}")
    for s in chosen:
        steps[s]()
    print(f"\nDone: {', '.join(chosen)}.")


if __name__ == "__main__":
    main()
