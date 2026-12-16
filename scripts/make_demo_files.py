"""SYNTHETIC files for demonstrating and testing the website's uploads -> examples/demo/.

    python scripts/make_demo_files.py

No NHIS record and no real person is used: every value is drawn at random (ids start with SYNTH_), and the outcome is
simulated from age and smoking. The functions are also used by tests/test_platform.py to build fixtures.
"""

import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from lung_cancer_pipeline import config as C  # noqa: E402

OUT = Path(__file__).resolve().parents[1] / "examples" / "demo"
FIELDS = C.input_fields("reduced")

PERSON_LINES = [  # one synthetic person; deliberately incomplete and partly non-standard, to show the review step
    "SYNTHETIC DEMONSTRATION DOCUMENT - not a real person",
    "Age: 67 years",
    "Sex: F",
    "Race/ethnicity: White",
    "Education: Some college",
    "Smoking status: Former",
    "E-cigarette: No",
    "Asthma: No",
    "High blood pressure: Yes",
    "Heart disease: No",
    "Diabetes: no",
    "COPD: Yes",
    "Pack-years: 30",
    "Income: $52,000",
]


def synthetic_rows(n, seed=0, labelled=True):
    rng = np.random.default_rng(seed)
    d = pd.DataFrame({f: rng.choice(C.CATEGORIES[f], n) for f in FIELDS if f != "age"})
    d.insert(0, "age", rng.integers(18, 86, n).astype(float))
    d.loc[rng.choice(n, max(1, n // 100), replace=False), "age"] = np.nan
    if labelled:
        ever = d["smoking_status"].isin(["Current", "Former"])
        logit = -5.2 + 0.07 * (d["age"].fillna(54) - 54) + 1.5 * ever
        d["lung_cancer"] = (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(int)
    d.insert(0, "person_id", [f"SYNTH_{seed}_{i}" for i in range(n)])
    return d


def make_pdf(lines):
    """A minimal one-page PDF with the lines as real (extractable) text, built by hand: no PDF library needed."""
    esc = [ln.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)") for ln in lines]
    content = "BT /F1 11 Tf 72 740 Td 15 TL " + " ".join(f"({t}) Tj T*" for t in esc) + " ET"
    objs = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        "<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
        "/Resources << /Font << /F1 5 0 R >> >> >>",
        f"<< /Length {len(content)} >>\nstream\n{content}\nendstream",
        "<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
    ]
    out, offsets = io.BytesIO(), []
    out.write(b"%PDF-1.4\n")
    for i, o in enumerate(objs, 1):
        offsets.append(out.tell())
        out.write(f"{i} 0 obj\n{o}\nendobj\n".encode("latin-1"))
    xref = out.tell()
    out.write(f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode())
    out.write("".join(f"{x:010d} 00000 n \n" for x in offsets).encode())
    out.write(f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode())
    return out.getvalue()


def make_docx(lines):
    """A minimal valid .docx (one paragraph per line)."""
    ns = 'xmlns:w="http://schemas.openxmlformats.org/wordprocessingml/2006/main"'
    esc = [ln.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;") for ln in lines]
    body = "".join(f"<w:p><w:r><w:t>{t}</w:t></w:r></w:p>" for t in esc)
    files = {
        "[Content_Types].xml": '<?xml version="1.0" encoding="UTF-8"?><Types xmlns="http://schemas.openxmlformats.org/'
        'package/2006/content-types"><Default Extension="rels" ContentType="application/vnd.openxmlformats-package.'
        'relationships+xml"/><Default Extension="xml" ContentType="application/xml"/><Override PartName="/word/'
        'document.xml" ContentType="application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml"/>'
        "</Types>",
        "_rels/.rels": '<?xml version="1.0" encoding="UTF-8"?><Relationships xmlns="http://schemas.openxmlformats.org/'
        'package/2006/relationships"><Relationship Id="rId1" Type="http://schemas.openxmlformats.org/officeDocument/'
        '2006/relationships/officeDocument" Target="word/document.xml"/></Relationships>',
        "word/document.xml": f'<?xml version="1.0" encoding="UTF-8"?><w:document {ns}><w:body>{body}</w:body></w:document>',
    }
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for name, text in files.items():
            z.writestr(name, text)
    return buf.getvalue()


def make_xlsx(df):
    buf = io.BytesIO()
    df.to_excel(buf, index=False, engine="openpyxl")
    return buf.getvalue()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "person_document.txt").write_text("\n".join(PERSON_LINES) + "\n", encoding="utf-8")
    (OUT / "person_document.pdf").write_bytes(make_pdf(PERSON_LINES))
    (OUT / "person_document.docx").write_bytes(make_docx(PERSON_LINES))
    batch = synthetic_rows(300, seed=11, labelled=False)
    batch.loc[3, "sex"] = "Other"  # invalid rows, to show that they are reported, not dropped silently
    batch.loc[7, "income_group"] = ""
    batch.loc[9, "age"] = 15
    batch.to_csv(OUT / "batch_unlabelled.csv", index=False)
    (OUT / "batch_unlabelled.xlsx").write_bytes(make_xlsx(batch))
    train = synthetic_rows(6000, seed=12, labelled=True)
    train.to_csv(OUT / "training_labelled.csv", index=False)
    print(f"wrote {OUT} ({int(train['lung_cancer'].sum())} synthetic cases in training_labelled.csv)")


if __name__ == "__main__":
    main()
