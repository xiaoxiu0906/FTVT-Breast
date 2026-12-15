"""Rebuild five-fold results and the prespecified McNemar comparison family."""
import argparse
import json
from pathlib import Path

import pandas as pd

from evaluation import summarize_cv
from models import CV


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True, help="Existing patient_cv output folder")
    args = parser.parse_args()
    expected = args.output / "cv_patient_folds.csv"
    config = args.output / "cv_config.json"
    models = json.loads(config.read_text(encoding="utf8")).get("comparison_models", CV) if config.is_file() else CV
    missing = [m for m in models if not (args.output / "cv" / m / "oof.csv").is_file()]
    if not expected.is_file() or missing:
        parser.error(f"Complete five-fold records are required. Missing models: {', '.join(missing)}.")
    assignments = pd.read_csv(expected, keep_default_na=False)
    summarize_cv(args.output, assignments, models)
    print(f"Rebuilt Tables 9 and 10 using {len(assignments)} patients and {len(models)} models.", flush=True)

