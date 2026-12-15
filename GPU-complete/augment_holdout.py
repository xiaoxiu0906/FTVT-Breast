"""Add one offline augmentation per original training slice in a saved hold-out dataset."""

import argparse
import json
from pathlib import Path
from shutil import copy2
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from PIL import Image

from data import FOLDERS, holdout
from preprocess import augment
from preprocess_holdout import QUOTAS


def build_augmented_holdout(source, output, seed):
    source, output = source.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")

    train, test = holdout(source, source / "manifest.csv")
    originals = pd.concat([train, test], ignore_index=True)
    if not originals.kind.eq("original").all():
        raise ValueError("Use the dataset of original slices as the input")
    for split, frame in zip(("Training", "Testing"), (train, test)):
        if frame.label.value_counts().to_dict() != dict.fromkeys(range(len(FOLDERS)), QUOTAS[split]):
            raise ValueError(f"Expected {QUOTAS[split]} originals per subtype in {split}")

    rng = np.random.default_rng(seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        stage = Path(temporary) / "dataset"
        for split in QUOTAS:
            for subtype in FOLDERS:
                (stage / split / subtype).mkdir(parents=True)

        records = []
        for row in originals.to_dict("records"):
            image_file = Path(row["path"])
            relative = image_file.relative_to(source)
            expected_parent = Path(row["split"]) / FOLDERS[row["label"]]
            if relative.parent != expected_parent:
                raise ValueError(f"Unexpected split or subtype in path: {relative}")
            row["path"] = row["original_path"] = relative.as_posix()
            copy2(image_file, stage / relative)
            records.append(row)

            if row["split"] == "Training":
                variant = relative.with_stem(f"{relative.stem}_aug")
                with Image.open(image_file) as image:
                    augment(image.convert("RGB"), rng).save(stage / variant)
                records.append(dict(row, sample_id=f"{row['sample_id']}_aug",
                                    path=variant.as_posix(), kind="augmented"))

        manifest = stage / "manifest.csv"
        pd.DataFrame(records).to_csv(manifest, index=False)
        augmented_train, copied_test = holdout(stage, manifest)
        counts = pd.read_csv(source / "split_counts.csv")
        counts["original_slices"] = counts.split.map(QUOTAS)
        counts["augmented_slices"] = np.where(counts.split.eq("Training"), QUOTAS["Training"], 0)
        counts["slices"] = counts.original_slices + counts.augmented_slices
        counts.to_csv(stage / "split_counts.csv", index=False)
        for name in ("patient_split.csv", "excluded_patients.csv", "preprocess_config.json"):
            copy2(source / name, stage / name)
        config = {"source": str(source), "seed": seed, "augmentations_per_training_original": 1,
                  "augmentation_function": "preprocess.augment"}
        (stage / "augmentation_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        if (len(augmented_train) != 2 * len(train)
                or augmented_train.kind.eq("augmented").sum() != len(train)
                or len(copied_test) != len(test)):
            raise RuntimeError("Incorrect original or augmented slice count")
        stage.rename(output)

    print(counts[["split", "subtype", "original_slices", "augmented_slices", "slices"]].to_string(index=False))
    print(f"Dataset saved to {output}")


def main():
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=root / "preprocess-holdout-crop")
    parser.add_argument("--output", type=Path, default=root / "preprocess-holdout-crop-augmented")
    parser.add_argument("--seed", type=int, default=42, help="Offline augmentation seed (default: 42)")
    args = parser.parse_args()
    try:
        build_augmented_holdout(args.source, args.output, args.seed)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Augmentation failed: {error}\n")


if __name__ == "__main__":
    main()
