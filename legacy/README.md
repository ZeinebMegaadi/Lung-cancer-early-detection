# legacy/

`app_demo_v0.py` is a verbatim copy of the earlier Streamlit demo (`app.py` before the final pipeline). It used the
demonstration model (`models/demo_logreg.*`, `scripts/demo_model.py`) and its own one-hot encoder, which duplicated
the training encoding (audit finding H4). It is kept for the record only and is not maintained; it will not run from
this folder (paths are relative to the repository root). The current app is `../app.py`, which scores through
`lung_cancer_pipeline.predict`, the same code as the API.
