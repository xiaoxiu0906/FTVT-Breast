"""Export the manuscript's 3,200 original training and 1,600 test MRI slices."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from functools import partial
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import nibabel as nib
import numpy as np
import pandas as pd
from PIL import Image
from sklearn.model_selection import train_test_split

from data import FOLDERS, labels_from_xlsx
from preprocess import allocate, as_slices, image_plane, volume_paths


QUOTAS = {"Training": 800, "Testing": 400}
TEST_FRACTION = 0.30


def split_patients(workspace, seed):
    labels = labels_from_xlsx(workspace)
    patients = pd.DataFrame(sorted(labels.items()), columns=["patient_id", "label"])
    train, test = train_test_split(
        patients, test_size=TEST_FRACTION, stratify=patients.label, random_state=seed
    )
    patients = pd.concat([train.assign(split="Training"), test.assign(split="Testing")])
    return patients.sort_values("patient_id", ignore_index=True)


def inspect_patient(workspace, key):
    try:
        (source,), mask_path, axis = volume_paths(workspace, key, channels=1)
        image = nib.load(source)
        mask = nib.load(mask_path)
        if (len(mask.shape) != 3 or image.shape != mask.shape
                or not np.allclose(image.affine, mask.affine, atol=1e-3)):
            raise ValueError("MRI and mask must share a 3D voxel grid")
        areas = (as_slices(mask, axis) > 0).sum(axis=(1, 2))
        eligible = np.flatnonzero(areas)
        if not eligible.size:
            raise ValueError("No tumour-bearing slices")
        return key, (source, mask_path, axis), {int(z): int(areas[z]) for z in eligible}, None
    except (OSError, ValueError, nib.filebasedimages.ImageFileError) as error:
        return key, None, None, str(error)


def find_candidates(workspace, patients, workers=1):
    specs, candidates, rejected = {}, {}, []
    with ThreadPoolExecutor(max_workers=workers) as pool:
        inspected = pool.map(partial(inspect_patient, workspace), patients.patient_id)
        for number, (key, spec, slices, error) in enumerate(inspected, start=1):
            if error is None:
                specs[key] = spec
                candidates[key] = slices
            else:
                rejected.append({"patient_id": key, "error": error})
            if number % 200 == 0:
                print(f"Checked {number}/{len(patients)} MRI/mask pairs", flush=True)
    return specs, candidates, pd.DataFrame(rejected, columns=["patient_id", "error"])


def select_slices(patients, candidates, seed, largest_crop=False):
    rng = np.random.default_rng(seed)
    eligible = patients[patients.patient_id.isin(candidates)]
    records = []
    for split, quota in QUOTAS.items():
        for label, subtype in enumerate(FOLDERS):
            group = eligible.loc[
                eligible.split.eq(split) & eligible.label.eq(label), "patient_id"
            ]
            available = sum(len(candidates[key]) for key in group)
            if available < quota:
                raise ValueError(
                    f"{split}/{subtype}: needs {quota} distinct tumour-bearing slices, "
                    f"but {len(group)} usable patients have only {available}."
                )
            # Cycle through patients, taking each patient's next ranked or randomly
            # ordered slice without replacement until the quota is met.
            for key, z in allocate(group, quota, candidates, rng, largest=largest_crop):
                records.append({
                    "patient_id": key, "label": label, "subtype": subtype, "split": split,
                    "z": z, "lesion_pixels": candidates[key][z],
                })
    plan = pd.DataFrame(records)
    if largest_crop:
        plan["lesion_area_rank"] = plan.groupby("patient_id").cumcount() + 1
        for key, rows in plan.groupby("patient_id"):
            ranked = sorted(candidates[key], key=lambda z: (-candidates[key][z], z))
            if rows.z.tolist() != ranked[:len(rows)]:
                raise RuntimeError(f"Selected slices are out of area order for {key}")
    return plan


def notebook_crop(data, mask):
    """Match the percentile normalization and centroid crop in Preprocessing-Crop."""
    if not np.isfinite(data).all():
        raise ValueError("Non-finite MRI intensity")
    lo, hi = np.percentile(data, [1, 99])
    adjusted = np.clip(data, lo, hi)
    if hi > lo:
        adjusted = (adjusted - lo) / (hi - lo) * 255
    else:
        adjusted = np.zeros_like(adjusted)
    plane = adjusted.astype(np.uint8)
    if plane.shape == (224, 224):
        return Image.fromarray(plane).convert("RGB")

    y, x = np.nonzero(mask)
    top = int(y.mean()) - 112
    left = int(x.mean()) - 112
    height, width = plane.shape
    window = plane[max(0, top):min(height, top + 224),
                   max(0, left):min(width, left + 224)]
    canvas = Image.new("L", (224, 224))
    canvas.paste(Image.fromarray(window), (max(0, -left), max(0, -top)))
    return canvas.convert("RGB")


def export_patient(workspace, stage, specs, largest_crop, patient_rows):
    key, rows = patient_rows
    source, mask_path, axis = specs[key]
    volume = as_slices(nib.load(source), axis)
    mask = as_slices(nib.load(mask_path), axis) > 0
    render = notebook_crop if largest_crop else image_plane
    suffix = ".jpg" if largest_crop else ".png"
    records = []
    for row in rows.to_dict("records"):
        z = row["z"]
        sample_id = f"{key.replace(':', '_')}_z{z:04d}"
        path = Path(row["split"]) / row["subtype"] / f"{sample_id}{suffix}"
        # One post-contrast phase, copied into the three RGB channels.
        render(volume[z], mask[z]).convert("RGB").save(stage / path)
        records.append(dict(
            row, sample_id=sample_id, path=path.as_posix(), kind="original",
            original_path=path.as_posix(), sources=source.relative_to(workspace).as_posix(),
            mask=mask_path.relative_to(workspace).as_posix(), slice_axis=axis,
        ))
    return records


def export_slices(workspace, stage, plan, specs, workers=1, largest_crop=False):
    for (split, subtype), _ in plan.groupby(["split", "subtype"]):
        (stage / split / subtype).mkdir(parents=True)
    records = []
    patient_groups = plan.groupby("patient_id")
    with ThreadPoolExecutor(max_workers=workers) as pool:
        exported = pool.map(partial(export_patient, workspace, stage, specs, largest_crop), patient_groups)
        for number, patient_records in enumerate(exported, start=1):
            records.extend(patient_records)
            if number % 200 == 0:
                print(f"Exported slices for {number}/{patient_groups.ngroups} patients", flush=True)
    return pd.DataFrame(records)


def build_holdout(workspace, output, seed, allow_exclusions, workers=1, largest_crop=True):
    workspace, output = workspace.resolve(), output.resolve()
    if output.exists():
        raise FileExistsError(f"Choose a new output directory: {output}")

    patients = split_patients(workspace, seed)
    specs, candidates, rejected = find_candidates(workspace, patients, workers=workers)
    if not rejected.empty and not allow_exclusions:
        details = "; ".join(f"{row.patient_id}: {row.error}" for row in rejected.head(5).itertuples())
        raise ValueError(f"{len(rejected)} unusable patients. First cases: {details}")
    if not rejected.empty:
        print(f"Excluding {len(rejected)} unusable patients within their assigned splits.", flush=True)
    plan = select_slices(patients, candidates, seed, largest_crop=largest_crop)

    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{output.name}-", dir=output.parent) as temporary:
        stage = Path(temporary) / "dataset"
        manifest = export_slices(workspace, stage, plan, specs, workers=workers, largest_crop=largest_crop)
        if (manifest.duplicated(["patient_id", "z"]).any()
                or manifest.groupby("patient_id").split.nunique().gt(1).any()):
            raise RuntimeError("Duplicate slice or cross-split patient detected")
        groups = ["split", "label"]
        counts = patients.groupby(groups).size().rename("assigned_patients").to_frame()
        counts = counts.join(manifest.groupby(groups).agg(
            represented_patients=("patient_id", "nunique"), slices=("sample_id", "size")
        )).reset_index()
        counts["subtype"] = counts.label.map(dict(enumerate(FOLDERS)))
        if not counts.slices.eq(counts.split.map(QUOTAS)).all():
            raise RuntimeError("Exported slice counts do not match the requested quotas")
        patients.to_csv(stage / "patient_split.csv", index=False)
        manifest.to_csv(stage / "manifest.csv", index=False)
        counts.to_csv(stage / "split_counts.csv", index=False)
        rejected.to_csv(stage / "excluded_patients.csv", index=False)
        config = {
            "workspace": str(workspace), "seed": seed, "test_fraction": TEST_FRACTION,
            "slice_quota": QUOTAS, "allow_exclusions": allow_exclusions,
            "phase": {"Duke": "post_1", "I-SPY2": "aqc_1"},
            "method": "largest-crop" if largest_crop else "random",
        }
        (stage / "preprocess_config.json").write_text(json.dumps(config, indent=2), encoding="utf-8")
        stage.rename(output)
    print(counts.drop(columns="label").to_string(index=False))
    print(f"Dataset saved to {output}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    workspace = Path(__file__).resolve().parents[2]
    parser.add_argument("--workspace", type=Path, default=workspace)
    parser.add_argument("--output", type=Path, help="New directory for both splits and CSV manifests")
    parser.add_argument("--seed", type=int, default=42, help="Split and sampling seed (default: 42)")
    parser.add_argument("--workers", type=int, default=1, help="Parallel MRI readers (default: 1)")
    parser.add_argument("--method", choices=["largest-crop", "random"], default="largest-crop",
                        help="Notebook-style area selection and crop, or the earlier random-slice PNG method")
    parser.add_argument("--allow-exclusions", action="store_true",
                        help="Record invalid cases and continue if each split can still meet its quotas")
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be at least 1")
    largest_crop = args.method == "largest-crop"
    folder = "preprocess-holdout-crop" if largest_crop else "preprocess-holdout"
    output = args.output or args.workspace / "FTVTBreast" / folder
    try:
        build_holdout(args.workspace, output, args.seed, args.allow_exclusions,
                      workers=args.workers, largest_crop=largest_crop)
    except (ValueError, OSError) as error:
        parser.exit(1, f"Preprocessing failed: {error}\n")


if __name__ == "__main__":
    main()
