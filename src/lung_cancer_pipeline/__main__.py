"""python -m lung_cancer_pipeline <command>

build-cohort    raw NHIS + clean file -> data/processed/cohort.csv.gz (asserts the corrected counts)
cv              repeated nested grouped CV on training rows -> results/final_v1/cv/
train           final models on all training rows -> models/final_v1/ (+ results/final_v1/final/)
evaluate-test   the single held-out test evaluation of the frozen models -> results/final_v1/test/ (runs once)
figures         figures and tables from the saved CSVs -> results/final_v1/figures/
predict FILE    score a JSON record (or list of records) with the primary artifact
"""

import argparse
import json
import logging
import sys

from . import config as C


def main(argv=None):
    ap = argparse.ArgumentParser(
        prog="python -m lung_cancer_pipeline", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("command", choices=["build-cohort", "cv", "train", "evaluate-test", "figures", "predict"])
    ap.add_argument("input", nargs="?", help="predict: JSON file with one record or a list of records ('-' = stdin)")
    ap.add_argument("--workers", type=int, default=16)
    ap.add_argument("--model-dir", default=str(C.MODELS))
    a = ap.parse_args(argv)
    if a.command != "predict":
        log_dir = C.RESULTS / "logs"
        log_dir.mkdir(parents=True, exist_ok=True)
        logging.basicConfig(
            level=logging.INFO,
            format="%(asctime)s %(name)s %(message)s",
            datefmt="%H:%M:%S",
            handlers=[
                logging.StreamHandler(),
                logging.FileHandler(log_dir / f"{a.command}.log", mode="w", encoding="utf-8"),
            ],
        )
    if a.command == "build-cohort":
        from . import data

        d = data.build_cohort()
        print(json.dumps(data.cohort_summary(d), indent=2))
    elif a.command == "cv":
        from . import cv

        cv.run(a.workers)
    elif a.command == "train":
        from . import final

        final.train(a.workers)
    elif a.command == "evaluate-test":
        from . import final

        final.evaluate_test()
    elif a.command == "figures":
        from . import figures

        figures.make_all()
    elif a.command == "predict":
        from . import predict

        if not a.input:
            ap.error("predict needs a JSON file (or '-' for stdin)")
        recs = json.load(sys.stdin if a.input == "-" else open(a.input, encoding="utf-8"))
        model = predict.load(a.model_dir)
        out = predict.predict(model, recs if isinstance(recs, list) else [recs])
        print(json.dumps(out if isinstance(recs, list) else out[0], indent=2))


if __name__ == "__main__":
    main()
