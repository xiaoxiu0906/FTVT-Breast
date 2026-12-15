"""Build a traceable patient-level DCE-MRI hold-out dataset from local volumes."""
import argparse
from collections import deque
import hashlib
import json
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd
from PIL import Image, ImageEnhance, ImageOps
from sklearn.model_selection import train_test_split

from data import FOLDERS, holdout, labels_from_xlsx

RESAMPLE = Image.Resampling.BILINEAR


def volume_paths(root, key, channels):
    cohort, name = key.split(":")
    if cohort == "Duke":
        case = root / "DukeDataset" / name
        files = [case / f"{phase}.img.gz" for phase in (("post_1",) if channels == 1 else ("pre", "post_1"))]
        return files, case / "segmentation.img.gz", 2
    case = root / "ISPY2Dataset" / name
    alias = case.with_name("ISPY2-" + name.rsplit("-", 1)[-1])
    if not case.is_dir() and alias.is_dir():
        case = alias
    prefix = f"{case.name}_spy2_vis1"
    phases = (1,) if channels == 1 else (0, 2, 5)
    files = [case / "dce" / f"{prefix}_dce_aqc_{phase}.nii.gz" for phase in phases]
    if channels == 3 and not files[-1].is_file():
        files[-1] = case / "dce" / f"{prefix}_dce_aqc_4.nii.gz"
    return files, case / "mask" / f"{prefix}_mask.nii.gz", 0


def as_slices(image, axis):
    return np.moveaxis(image.get_fdata(dtype=np.float32, caching="unchanged"), axis, 0)


def image_plane(data, mask, size=224, margin=16):
    if not np.isfinite(data).all():
        raise ValueError("Non-finite MRI intensity")
    lo, hi = np.percentile(data, [1, 99])
    adjusted = np.rint(np.clip((data - lo) / max(hi - lo, 1e-6), 0, 1) * 255).astype(np.uint8)
    y, x = np.nonzero(mask)
    crop = adjusted[max(0, min(y) - margin):max(y) + margin + 1,
                    max(0, min(x) - margin):max(x) + margin + 1]
    image = Image.fromarray(crop)
    w, h = image.size
    if max(w, h) > size:
        scale = size / max(w, h)
        image = image.resize((max(1, round(w * scale)), max(1, round(h * scale))), RESAMPLE)
    canvas = Image.new("L", (size, size))
    canvas.paste(image, ((size - image.width) // 2, (size - image.height) // 2))
    return canvas


def augment(image, rng):
    if rng.random() < .5:
        image = ImageOps.mirror(image)
    if rng.random() < .5:
        image = ImageOps.flip(image)
    image = image.rotate(float(rng.uniform(-10, 10)), resample=RESAMPLE,
                         translate=tuple(rng.integers(-6, 7, size=2).tolist()))
    image = ImageEnhance.Brightness(image).enhance(float(rng.uniform(.9, 1.1)))
    return ImageEnhance.Contrast(image).enhance(float(rng.uniform(.9, 1.1)))


def allocate(group, quota, planes, rng, largest):
    if quota < len(group):
        raise ValueError("Quota must cover at least one slice for each eligible patient")
    queues = []
    for key in sorted(group):
        candidates = planes[key]
        if largest:
            sequence = sorted(candidates, key=lambda z: (-candidates[z], z))
        else:
            sequence = rng.permutation(list(candidates)).tolist()
        queues.append((key, deque(sequence)))
    rng.shuffle(queues)
    cycle = deque(queues)
    selected = []
    while len(selected) < quota and cycle:
        key, queue = cycle.popleft()
        selected.append((key, int(queue.popleft())))
        if queue:
            cycle.append((key, queue))
    if len(selected) < quota:
        raise ValueError(f"Only {len(selected)} distinct eligible slices for requested quota {quota}")
    return selected


def prepare(args):
    patient_split = getattr(args, "patient_split", None)
    source_manifest = getattr(args, "source_manifest", None)
    source_samples = getattr(args, "source_samples_per_class", None)
    if patient_split:
        fixed = pd.read_csv(patient_split, dtype={"patient_id": str})
        if (not {"patient_id", "label", "split"} <= set(fixed) or fixed.patient_id.isna().any()
                or fixed.patient_id.duplicated().any() or not fixed.label.isin(range(len(FOLDERS))).all()
                or not fixed.patient_id.str.fullmatch(r"(?:Duke:Breast_MRI_\d+|I-SPY2:ACRIN-6698-\d+)").all()
                or set(fixed.split) != {"Training", "Testing"}):
            raise ValueError("The fixed patient split contains invalid IDs, labels or partitions")
        cohort = fixed[["patient_id", "label", "split"]].sort_values("patient_id")
        if args.patients_per_class:
            parts = []
            for split, quota in (("Training", args.train_quota), ("Testing", args.test_quota)):
                rows = cohort.loc[cohort.split.eq(split)]
                parts.append(rows.groupby("label", group_keys=False).sample(
                    n=min(args.patients_per_class, quota), random_state=args.seed))
            cohort = pd.concat(parts)
    else:
        labels = labels_from_xlsx(args.workspace)
        cohort = pd.DataFrame(sorted(labels.items()), columns=["patient_id", "label"])
        if args.patients_per_class:
            cohort = cohort.groupby("label", group_keys=False).sample(
                n=args.patients_per_class, random_state=args.seed)
        train, test = train_test_split(cohort, test_size=.30, stratify=cohort.label, random_state=args.seed)
        cohort = pd.concat([train.assign(split="Training"), test.assign(split="Testing")])
    if source_manifest:
        partitions = holdout(source_manifest.parent, source_manifest)
        planned = pd.concat(partitions, ignore_index=True)
        membership = planned[["patient_id", "label", "split"]].drop_duplicates()
        if not membership.set_index("patient_id").sort_index().equals(
                cohort.set_index("patient_id")[["label", "split"]].sort_index()):
            raise ValueError("Source slices disagree with the fixed patient split")
        if source_samples:
            planned = planned.groupby(["split", "label"], sort=False).head(source_samples)
        planned = planned.loc[planned.kind.eq("original"),
                              ["patient_id", "label", "split", "z", "lesion_pixels", "sample_id"]]
        cohort = cohort.loc[cohort.patient_id.isin(planned.patient_id)]
    spec, planes, rejected = {}, {}, []
    args.output.mkdir(parents=True, exist_ok=True)
    if (args.output / "manifest.csv").exists():
        raise FileExistsError("Choose a fresh output directory for preprocessing")
    cfg = dict(workspace=str(args.workspace.resolve()), channels=args.channels, seed=args.seed,
               train_quota=args.train_quota, test_quota=args.test_quota,
               patients_per_class=args.patients_per_class, largest_first=args.largest_first,
               allow_exclusions=args.allow_exclusions)
    if patient_split:
        cfg["patient_split"] = str(patient_split.resolve())
        cfg["patient_split_sha256"] = hashlib.sha256(patient_split.read_bytes()).hexdigest()
    if source_manifest:
        cfg["source_manifest"] = str(source_manifest.resolve())
        cfg["source_manifest_sha256"] = hashlib.sha256(source_manifest.read_bytes()).hexdigest()
        cfg["source_samples_per_class"] = source_samples
    config = args.output / "preprocess_config.json"
    if config.exists() and json.loads(config.read_text(encoding="utf8")) != cfg:
        raise ValueError("Preprocessing parameters changed; choose a fresh output directory")
    config.write_text(json.dumps(cfg, indent=2), encoding="utf8")
    cohort.to_csv(args.output / "patient_split.csv", index=False)
    for idx, key in enumerate(cohort.patient_id, 1):
        try:
            sources, mask_path, axis = volume_paths(args.workspace, key, args.channels)
            mask = nib.load(mask_path)
            for source in sources:
                image = nib.load(source)
                if image.shape != mask.shape or not np.allclose(image.affine, mask.affine, atol=1e-3):
                    raise ValueError("Image and mask grids differ")
            m = as_slices(mask, axis)
            areas = (m > 0).sum((1, 2))
            eligible = np.flatnonzero(areas)
            if not eligible.size:
                raise ValueError("No tumour-bearing slice")
            planes[key] = {int(z): int(areas[z]) for z in eligible}
            spec[key] = sources, mask_path, axis
        except (ValueError, OSError, nib.filebasedimages.ImageFileError) as error:
            rejected.append(dict(patient_id=key, error=str(error)))
        if idx % 100 == 0:
            print(f"Checked {idx}/{len(cohort)} masks", flush=True)
    pd.DataFrame(rejected, columns=["patient_id", "error"]).to_csv(args.output / "excluded_patients.csv", index=False)
    if rejected and not args.allow_exclusions:
        raise ValueError(f"{len(rejected)} unavailable or invalid cases. See excluded_patients.csv.")
    rng = np.random.default_rng(args.seed)
    if source_manifest:
        omitted = planned.loc[~planned.patient_id.isin(spec)]
        omitted.to_csv(args.output / "excluded_slices.csv", index=False)
        plan = planned.loc[planned.patient_id.isin(spec)]
        if any(row.z not in planes[row.patient_id] for row in plan.itertuples(index=False)):
            raise ValueError("A fixed axial slice no longer overlaps its registered tumour mask")
    else:
        selected = []
        for (split, label), rows in cohort[cohort.patient_id.isin(spec)].groupby(["split", "label"]):
            quota = args.train_quota if split == "Training" else args.test_quota
            for key, z in allocate(rows.patient_id, quota, planes, rng, args.largest_first):
                selected.append(dict(patient_id=key, label=label, split=split, z=z, lesion_pixels=planes[key][z]))
        plan = pd.DataFrame(selected)
    if set(zip(plan.split, plan.label)) != {(s, i) for s in ("Training", "Testing") for i in range(4)}:
        raise ValueError("A split or subtype has no eligible patients")
    plan.to_csv(args.output / "slice_plan.csv", index=False)
    manifest = []
    for idx, (key, rows) in enumerate(plan.groupby("patient_id"), 1):
        sources, mask_path, axis = spec[key]
        mask = as_slices(nib.load(mask_path), axis) > 0
        images = [as_slices(nib.load(path), axis) for path in sources]
        for row in rows.to_dict("records"):
            z = row["z"]
            channels = [image[z] for image in images]
            if args.channels == 3 and len(channels) == 2:
                channels.append(channels[1] - channels[0])
            planes_out = [image_plane(channel, mask[z]) for channel in channels]
            image = planes_out[0] if args.channels == 1 else Image.merge("RGB", planes_out)
            tag = row.get("sample_id", key.split(":")[1] + f"_z{z:04}")
            image_folder = Path(row["split"]) / FOLDERS[row["label"]]
            (args.output / image_folder).mkdir(parents=True, exist_ok=True)
            original = (image_folder / f"{tag}.png").as_posix()
            row["sources"] = "|".join(str(path.relative_to(args.workspace)) for path in sources)
            manifest.append(dict(row, sample_id=tag, path=original, kind="original", original_path=original))
            image.save(args.output / original)
            if row["split"] == "Training":
                augmented = (image_folder / f"{tag}_aug.png").as_posix()
                augment(image, rng).save(args.output / augmented)
                manifest.append(dict(row, sample_id=f"{tag}_aug", path=augmented,
                                     kind="augmented", original_path=original))
        if idx % 100 == 0:
            print(f"Exported {idx}/{plan.patient_id.nunique()} patients", flush=True)
    output = pd.DataFrame(manifest)
    output.groupby(["split", "label", "kind"]).agg(slices=("sample_id", "size"),
        patients=("patient_id", "nunique")).reset_index().to_csv(args.output / "slice_counts.csv", index=False)
    selected = output.groupby(["split", "label", "kind"]).size().unstack(fill_value=0)
    assigned = cohort.groupby(["split", "label"]).patient_id.nunique().rename("assigned_patients")
    eligible = plan.groupby(["split", "label"]).patient_id.nunique().rename("represented_patients")
    pd.concat([assigned, eligible, selected], axis=1).reset_index().to_csv(
        args.output / "Table_02_holdout_counts.csv", index=False)
    temporary = args.output / "manifest.tmp"
    output.to_csv(temporary, index=False)
    temporary.replace(args.output / "manifest.csv")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--channels", type=int, choices=[1, 3], default=1)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--train-quota", type=int, default=800)
    parser.add_argument("--test-quota", type=int, default=400)
    parser.add_argument("--patients-per-class", type=int, help="Small test of the pipeline")
    parser.add_argument("--patient-split", type=Path, help="Reuse the specified Training/Testing patient allocation")
    parser.add_argument("--source-manifest", type=Path, help="Rebuild exactly the original slices from this hold-out manifest")
    parser.add_argument("--source-samples-per-class", type=int, help="Match a development subset of the source manifest")
    parser.add_argument("--largest-first", action="store_true")
    parser.add_argument("--allow-exclusions", action="store_true")
    args = parser.parse_args()
    if args.source_manifest and (not args.patient_split or args.patients_per_class):
        parser.error("--source-manifest requires --patient-split and uses its own source sample selection.")
    if args.source_samples_per_class is not None and (not args.source_manifest or args.source_samples_per_class < 2):
        parser.error("Provide --source-manifest and select at least two source samples per subtype.")
    prepare(args)

