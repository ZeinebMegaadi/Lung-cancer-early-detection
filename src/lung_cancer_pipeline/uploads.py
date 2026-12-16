"""Uploaded files for the website: file checks, text/table reading, document field extraction, dataset validation.

Everything works on bytes in memory; nothing here writes an upload to disk. Validation of every record is
predict.validate (the same check the API and CLI use), so the schema is defined once: the model manifest.

Document extraction is deliberately conservative: it reads "Label: value" lines, accepts only labels from a fixed
synonym list and values that map to the schema, and marks every field explicit / inferred / ambiguous / missing.
Nothing is guessed from free text, and nothing is scored until a person has reviewed and confirmed the values.
"""

import io
import math
import re
import zipfile
from xml.etree import ElementTree

import pandas as pd

from .predict import validate

MAX_BYTES = 5 * 1024 * 1024  # per upload
MAX_UNZIPPED = 50 * 1024 * 1024  # XLSX/DOCX are zip files: refuse archives that expand beyond this (zip bombs)
MAX_ROWS = 50_000
MAX_PDF_PAGES = 20
DOCUMENT_KINDS = {"pdf", "docx", "txt"}
DATASET_KINDS = {"csv", "xlsx"}
TARGET = "lung_cancer"
MIN_TRAIN_CASES = 50  # labelled cases (and non-cases) needed before a dataset can be used for candidate training

FIELD_HELP = {  # from data/clean/data_dictionary.csv (NHIS variable in brackets)
    "age": "Age in years at interview, 18-85 (85 = 85 or older) [AGEP_A]. Leave empty if unknown: the model then "
    "uses the training median (54).",
    "sex": "Sex as recorded in the survey [SEX_A].",
    "race_ethnicity": "Hispanic origin and race, NHIS grouping [HISPALLP_A]. No 'Unknown' level (NHIS imputes it).",
    "education": "Highest education level, grouped [EDUC_A / EDUCP_A].",
    "income_group": "Family income relative to the poverty line: below (<1x), low (1-2x), middle (2-4x), high (4x+) "
    "[RATCAT_A]. A dollar amount cannot be converted without household size. No 'Unknown' level.",
    "smoking_status": "Cigarette smoking: Current / Former / Never [SMKCIGST_A]. The model uses only Ever vs Never.",
    "ever_ecigarette": "Ever used an e-cigarette [ECIGEV_A].",
    "asthma": "Ever had asthma [ASEV_A].",
    "hypertension": "Ever told high blood pressure [HYPEV_A].",
    "heart_disease": "Ever told coronary heart disease [CHDEV_A].",
    "diabetes": "Ever told diabetes [DIBEV_A].",
}
GROUPS = {
    "Demographics": ["age", "sex", "race_ethnicity"],
    "Socioeconomic": ["education", "income_group"],
    "Tobacco": ["smoking_status", "ever_ecigarette"],
    "Health conditions (ever told)": ["asthma", "hypertension", "heart_disease", "diabetes"],
}

# ------------------------------------------------------------------------------------------------- document labels
LABELS = {
    "age": ["age", "age years", "age in years", "current age", "age at interview"],
    "sex": ["sex", "gender", "sex at birth"],
    "race_ethnicity": ["race", "ethnicity", "race ethnicity", "race and ethnicity", "hispanic origin and race"],
    "education": ["education", "education level", "highest education", "highest education level"],
    "income_group": ["income group", "income to poverty", "income to poverty ratio", "poverty status", "income"],
    "smoking_status": ["smoking", "smoking status", "cigarette smoking", "smoker", "tobacco use", "tobacco"],
    "ever_ecigarette": [
        "e cigarette",
        "ecigarette",
        "e cigarettes",
        "ever used e cigarette",
        "ever ecigarette",
        "vaping",
        "ever vaped",
        "electronic cigarette",
    ],  # fmt: skip
    "asthma": ["asthma", "ever had asthma", "asthma history"],
    "hypertension": ["hypertension", "high blood pressure", "ever told high blood pressure"],
    "heart_disease": ["heart disease", "coronary heart disease", "chd", "ever told coronary heart disease"],
    "diabetes": ["diabetes", "ever told diabetes", "diabetes mellitus"],
}
LABEL_TO_FIELD = {lab: f for f, labs in LABELS.items() for lab in labs}
KNOWN_OTHER = {  # labels we recognise but this model does not use; told to the user, never silently dropped
    "copd": "COPD is in the full (sensitivity) feature set only: it may be a consequence of a diagnosis",
    "bmi": "BMI is in the full (sensitivity) feature set only",
    "general health": "self-rated health is in the full (sensitivity) feature set only",
    "pack years": "pack-years are not collected by NHIS and are not used",
    "lung cancer": "the outcome itself is never an input",
    "diagnosis": "diagnoses other than the listed conditions are not used",
}
_YES = {"yes": "Yes", "no": "No", "unknown": "Unknown"}
_YES_INFERRED = {"y": "Yes", "true": "Yes", "1": "Yes", "present": "Yes", "diagnosed": "Yes",
                 "n": "No", "false": "No", "0": "No", "none": "No", "never": "No", "absent": "No",
                 "not sure": "Unknown", "don't know": "Unknown", "dont know": "Unknown", "refused": "Unknown"}  # fmt: skip
INFERRED = {  # normalised value -> schema value, marked 'inferred' (needs a person's confirmation)
    "sex": {"f": "Female", "woman": "Female", "m": "Male", "man": "Male"},
    "race_ethnicity": {
        "latino": "Hispanic",
        "latina": "Hispanic",
        "latinx": "Hispanic",
        "african american": "Black",
        "black or african american": "Black",
        "american indian": "AIAN",
        "alaska native": "AIAN",
        "american indian or alaska native": "AIAN",
        "multiracial": "Other or multiple",
        "multiple": "Other or multiple",
        "other": "Other or multiple",
    },  # fmt: skip
    "education": {
        "high school": "High school / GED",
        "ged": "High school / GED",
        "associate": "Some college",
        "associate degree": "Some college",
        "bachelor's": "Bachelor",
        "bachelors": "Bachelor",
        "bachelor's degree": "Bachelor",
        "master's": "Graduate",
        "masters": "Graduate",
        "phd": "Graduate",
        "doctorate": "Graduate",
        "graduate degree": "Graduate",
    },  # fmt: skip
    "income_group": {"below poverty line": "Below poverty", "poor": "Below poverty"},
    "smoking_status": {
        "never smoked": "Never",
        "non smoker": "Never",
        "nonsmoker": "Never",
        "non-smoker": "Never",
        "ex smoker": "Former",
        "ex-smoker": "Former",
        "quit": "Former",
        "former smoker": "Former",
        "current smoker": "Current",
        "smokes": "Current",
        "smoker": "Current",
    },  # fmt: skip
}
_LINE = re.compile(r"^\s*[-*•]?\s*([A-Za-z][A-Za-z0-9 _/()'\-]{0,60}?)\s*[:=]\s*(.*?)\s*$")


class UploadError(ValueError):
    """A problem with an uploaded file; the message is safe to show to the user (no paths or internals)."""


def _norm(s):
    return re.sub(r"\s+", " ", re.sub(r"[_/\-]", " ", str(s).lower())).strip(" .")


# ------------------------------------------------------------------------------------------------- file handling
def sniff(filename, raw, allowed):
    """Return the file kind ('csv', 'xlsx', 'pdf', 'docx', 'txt') after checking extension, size and CONTENT."""
    kind = (filename or "").rsplit(".", 1)[-1].lower() if "." in (filename or "") else ""
    if kind not in allowed:
        raise UploadError(f"unsupported file type '.{kind}'; accepted here: {', '.join(sorted(allowed))}")
    if not raw:
        raise UploadError("the file is empty")
    if len(raw) > MAX_BYTES:
        raise UploadError(f"the file is larger than {MAX_BYTES // (1024 * 1024)} MB")
    if kind == "pdf" and not raw.startswith(b"%PDF-"):
        raise UploadError("the file does not look like a PDF (missing %PDF header)")
    if kind in ("xlsx", "docx"):
        member = "xl/workbook.xml" if kind == "xlsx" else "word/document.xml"
        try:
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                if member not in z.namelist():
                    raise UploadError(f"the file is not a valid .{kind} document")
                if sum(i.file_size for i in z.infolist()) > MAX_UNZIPPED:
                    raise UploadError("the document expands to more than 50 MB when unpacked; refused")
        except zipfile.BadZipFile as e:
            raise UploadError(f"the file is not a valid .{kind} document") from e
    if kind in ("csv", "txt"):
        if b"\x00" in raw:
            raise UploadError("the file contains binary data; expected plain text")
        try:
            raw.decode("utf-8-sig")
        except UnicodeDecodeError as e:
            raise UploadError("the file is not UTF-8 text") from e
    return kind


def text_of(kind, raw):
    """Plain text of a document (pdf / docx / txt)."""
    if kind == "txt":
        return raw.decode("utf-8-sig")
    if kind == "docx":
        ns = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
        try:
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                root = ElementTree.fromstring(z.read("word/document.xml"))  # noqa: S314 (no external entities; expat limits expansion)
        except (ElementTree.ParseError, zipfile.BadZipFile, KeyError) as e:
            raise UploadError("the DOCX file could not be read (damaged or unsupported)") from e
        return "\n".join("".join(t.text or "" for t in p.iter(f"{ns}t")) for p in root.iter(f"{ns}p"))
    if kind == "pdf":
        from pypdf import PdfReader
        from pypdf.errors import PdfReadError

        try:
            reader = PdfReader(io.BytesIO(raw))
            if reader.is_encrypted:
                raise UploadError("the PDF is encrypted; upload an unprotected copy")
            if len(reader.pages) > MAX_PDF_PAGES:
                raise UploadError(f"the PDF has more than {MAX_PDF_PAGES} pages")
            text = "\n".join(page.extract_text() or "" for page in reader.pages)
        except UploadError:
            raise
        except (PdfReadError, ValueError, KeyError, TypeError) as e:
            raise UploadError("the PDF could not be read (damaged or unsupported)") from e
        if not text.strip():
            raise UploadError("the PDF contains no extractable text (a scanned image?); OCR is not supported")
        return text
    raise UploadError(f"'{kind}' is not a document type")


def table_of(kind, raw):
    """DataFrame of strings (csv / xlsx, first sheet). Empty cells are ''."""
    try:
        if kind == "csv":
            d = pd.read_csv(io.BytesIO(raw), dtype=str, keep_default_na=False, nrows=MAX_ROWS + 1)
        elif kind == "xlsx":
            d = pd.read_excel(io.BytesIO(raw), dtype=str, keep_default_na=False, engine="openpyxl", nrows=MAX_ROWS + 1)
        else:
            raise UploadError(f"'{kind}' is not a table type")
    except UploadError:
        raise
    except Exception as e:  # parser errors of all kinds: report generically, never the internals
        raise UploadError(f"the {kind.upper()} file could not be parsed as a table") from e
    if len(d) > MAX_ROWS:
        raise UploadError(f"more than {MAX_ROWS} rows; split the file")
    if d.empty:
        raise UploadError("the table has no data rows")
    d.columns = [str(c).strip() for c in d.columns]
    return d.map(lambda v: "" if v is None or (isinstance(v, float) and math.isnan(v)) else str(v).strip())


# ------------------------------------------------------------------------------------------------- documents
def _map_value(field, value, schema):
    """(schema value or None, status, note)."""
    v = _norm(value)
    if not v:
        return None, "ambiguous", "label present but no value"
    if field == "age":
        m = re.fullmatch(r"(\d{1,3}(?:\.\d+)?)\s*(years?( old)?|y|yrs?)?", v)
        if not m:
            return None, "ambiguous", "not a single number of years"
        age = float(m.group(1))
        lo, hi = schema["age_range"]
        if age < lo:
            return None, "invalid", f"below {lo}: outside the population the model was built on"
        if age > hi:
            return float(hi), "inferred", f"{hi} = '{hi} or older' (NHIS top-code)"
        return age, "explicit" if m.group(2) is None else "inferred", ""
    allowed = schema["categories"][field]
    exact = {_norm(a): a for a in allowed}
    if v in exact:
        return exact[v], "explicit", ""
    if allowed[:3] == ["No", "Yes", "Unknown"]:
        if v in _YES:
            return _YES[v], "explicit", ""
        if v in _YES_INFERRED:
            return _YES_INFERRED[v], "inferred", f"read '{value}' as {_YES_INFERRED[v]}"
    hit = INFERRED.get(field, {}).get(v)
    if hit:
        return hit, "inferred", f"read '{value}' as {hit}"
    return None, "ambiguous", "value not recognised; choose one of the listed answers"


def extract_fields(text, schema):
    """Per schema field: {value, status, source_label, note}. status: explicit (label and value match the schema
    exactly), inferred (mapped from a synonym: check it), ambiguous (found but not usable, or conflicting), invalid,
    missing (not in the document). Also lists labels found that this model does not use."""
    found, unused = {}, []
    for line in text.splitlines():
        m = _LINE.match(line)
        if not m:
            continue
        label, value = _norm(m.group(1)), m.group(2)
        field = LABEL_TO_FIELD.get(label)
        if field is None:
            note = next((n for k, n in KNOWN_OTHER.items() if k in label), "not used by this model")
            if label not in {u["label"] for u in unused}:
                unused.append({"label": m.group(1).strip()[:60], "note": note})
            continue
        found.setdefault(field, []).append((m.group(1).strip(), value))
    fields = {}
    for f in schema["fields"]:
        hits = found.get(f, [])
        if not hits:
            fields[f] = {"value": None, "status": "missing", "source_label": None, "note": "not found in the document"}
            continue
        mapped = [(lab, *_map_value(f, val, schema)) for lab, val in hits]
        values = {m[1] for m in mapped if m[1] is not None}
        lab, val, status, note = mapped[0]
        if len(values) > 1:
            fields[f] = {"value": None, "status": "ambiguous", "source_label": lab,
                         "note": "the document gives conflicting values"}  # fmt: skip
        else:
            fields[f] = {"value": val, "status": status, "source_label": lab, "note": note}
    counts = {s: sum(v["status"] == s for v in fields.values()) for s in ("explicit", "inferred", "ambiguous", "invalid", "missing")}  # fmt: skip
    return {
        "fields": fields,
        "counts": counts,
        "unused_labels": unused,
        "complete": counts["explicit"] + counts["inferred"] == len(schema["fields"]),
        "note": "Values are suggestions read from 'Label: value' lines. Review every field, fill in the missing ones "
        "and confirm before a score is computed. A clinical document is not an NHIS interview: answers may be "
        "defined differently.",
    }


# ------------------------------------------------------------------------------------------------- datasets
ID_PATTERN = re.compile(r"(^|_)(id|ids|hhx|person|participant|patient|name|ssn|mrn|dob|birth|address|phone|email|zip)($|_)", re.I)  # fmt: skip
LEAKAGE = {"canev_a", "lungcan_a", "lung_cancer_ever", "cancer", "diagnosis", "age_at_diagnosis", "years_since_dx",
           "dx_group", "n_cancers", "dx_topcoded", "lungcan", "canev"}  # fmt: skip


def _record(row, fields):
    rec = {f: row[f] for f in fields}
    a = rec.get("age", "")
    if a == "":
        rec["age"] = None
    else:
        try:
            rec["age"] = float(a)
        except ValueError:
            rec["age"] = a  # left as text: validate() reports it
    return rec


def validate_dataset(d, schema, schema_version):
    """(report, usable records, their 0/1 labels or [], their file line numbers). Rows are never dropped silently: every excluded row is counted with its
    reasons. Identifier-like and outcome-derived columns are reported, ignored, and never returned or stored."""
    fields = schema["fields"]
    cols = list(d.columns)
    missing = [f for f in fields if f not in cols]
    identifiers = [c for c in cols if ID_PATTERN.search(c) and c not in fields]
    leakage = [c for c in cols if c.lower() in LEAKAGE]
    unexpected = [c for c in cols if c not in fields and c != TARGET and c not in identifiers and c not in leakage]
    hints = {c: f for c in unexpected for f in fields if _norm(c).replace(" ", "_") == f and c != f}
    report = {
        "schema_version": schema_version,
        "rows": int(len(d)),
        "columns": {
            "required": fields,
            "missing": missing,
            "identifier_like_ignored": identifiers,
            "outcome_derived_ignored": leakage,
            "unexpected_ignored": unexpected,
            "rename_hints": hints,
            "target_present": TARGET in cols,
        },
    }
    if missing:
        report |= {"valid": False, "usable_rows": 0, "suitable_for": {"inference": False, "training": False},
                   "reasons": [f"missing required column(s): {', '.join(missing)}"]}  # fmt: skip
        return report, [], [], []
    row_errors, problem_counts, records, labels, kept = [], {}, [], [], []
    for i, row in enumerate(d.to_dict("records")):
        rec = _record(row, fields)
        try:
            validate(rec, schema)
        except ValueError as e:
            msg = str(e)
            for f in fields:
                if re.search(rf"(^|; ){f} must", msg):
                    problem_counts[f] = problem_counts.get(f, 0) + 1
            if len(row_errors) < 200:
                row_errors.append({"row": i + 2, "problem": msg})  # +2: header line, 1-based
            continue
        records.append(rec)
        kept.append(i)
        labels.append(row.get(TARGET, ""))
    excluded = len(d) - len(records)
    dup_answers = int(pd.DataFrame(records).duplicated().sum()) if records else 0
    report |= {
        "usable_rows": len(records),
        "excluded_rows": excluded,
        "excluded_by_problem": problem_counts,
        "row_errors_first_200": row_errors,
        "age_missing_rows": sum(r["age"] is None for r in records),
        "duplicate_answer_patterns": dup_answers,
        "duplicate_note": "identical answer patterns are expected in survey data (11 coarse fields) and are kept",
    }
    reasons = []
    # identifiers: used only to check uniqueness, then discarded
    dup_ids = int(d[identifiers[0]].iloc[kept].duplicated().sum()) if identifiers and kept else 0
    report["duplicate_identifiers"] = dup_ids
    y = []
    if TARGET in cols:
        lab = pd.Series(labels, dtype=str).str.strip().replace({"1.0": "1", "0.0": "0"})
        ok = lab.isin(["0", "1"])
        y = lab.where(ok).to_list()
        report["target"] = {
            "column": TARGET,
            "definition": "1 = ever told by a doctor they had lung cancer (NHIS CANEV_A + LUNGCAN_A); 0 = not",
            "labelled_rows": int(ok.sum()),
            "invalid_or_missing_labels": int((~ok).sum()),
            "positives": int((lab == "1").sum()),
            "negatives": int((lab == "0").sum()),
        }
        t = report["target"]
        n = t["positives"] + t["negatives"]
        t["prevalence"] = t["positives"] / n if n else None
        t["severe_imbalance"] = bool(n and min(t["positives"], t["negatives"]) / n < 0.10)
        if t["invalid_or_missing_labels"]:
            reasons.append(f"{t['invalid_or_missing_labels']} usable row(s) have no valid 0/1 label")
        if min(t["positives"], t["negatives"]) < MIN_TRAIN_CASES:
            reasons.append(f"training needs at least {MIN_TRAIN_CASES} labelled cases and {MIN_TRAIN_CASES} non-cases")
        if dup_ids:
            reasons.append(f"{dup_ids} duplicate identifier(s): the same person may appear twice")
    else:
        reasons.append(f"no '{TARGET}' column: the data can be scored but not used for training")
    inference = len(records) > 0
    training = bool(TARGET in cols and not reasons)
    if excluded:
        reasons.insert(0, f"{excluded} row(s) excluded by validation (see row errors)")
    report |= {
        "valid": excluded == 0,
        "suitable_for": {"inference": inference, "training": training},
        "reasons": reasons,
    }
    return report, records, y, [i + 2 for i in kept]  # file line numbers of the usable rows (header = line 1)
