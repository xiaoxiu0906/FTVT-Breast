"""Unified entry point for the breast DCE-MRI CUDA experiments."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from models import ALL

CODE = Path(__file__).resolve().parent
TRAIN_STAGES = ("legacy", "holdout1", "holdout3", "ablation1", "ablation3")
PAPER_STAGES = ("paper-inputs", "paper-cv", "statistics", "paper-holdout", "paper-ablation",
                "paper-xai3", "paper-figures", "benchmark")
STAGES = ("all", "paper", "raw1", "raw3", *TRAIN_STAGES, "cv", *PAPER_STAGES,
          "figures", "historical", "original")
FULL_STAGES = ("legacy", "holdout1", "holdout3", "ablation1", "ablation3",
               "cv", "statistics", "figures", "benchmark", "historical")


def launch(script, *argv, **kwargs):
    command = [sys.executable, "-u", str(CODE / script), *map(str, argv)]
    print(f"\n>>> {subprocess.list2cmdline(command)}", flush=True)
    subprocess.run(command, cwd=CODE, check=True, **kwargs)


def raw_config(args, channels):
    return dict(workspace=str(args.workspace), channels=channels, seed=args.seed,
                train_quota=8 if args.smoke else 800, test_quota=4 if args.smoke else 400,
                patients_per_class=6 if args.smoke else None, largest_first=args.largest_first,
                allow_exclusions=args.allow_exclusions)


def raw_data(args, channels, source_manifest=None):
    output = args.output / (f"matched_data_{channels}ch" if source_manifest else f"data_{channels}ch")
    manifest = output / "manifest.csv"
    config = raw_config(args, channels)
    if source_manifest:
        patient_split = source_manifest.parent / "patient_split.csv"
        config["patient_split"] = str(patient_split.resolve())
        config["patient_split_sha256"] = hashlib.sha256(patient_split.read_bytes()).hexdigest()
        config["source_manifest"] = str(source_manifest.resolve())
        config["source_manifest_sha256"] = hashlib.sha256(source_manifest.read_bytes()).hexdigest()
        config["patients_per_class"] = None
        config["source_samples_per_class"] = 4 if args.smoke else None
    if manifest.exists():
        path = output / "preprocess_config.json"
        if not path.exists() or json.loads(path.read_text(encoding="utf8")) != config:
            raise ValueError(f"Cannot reuse the preprocessing output with these settings: {output}")
        return manifest
    options = []
    if config["patients_per_class"]:
        options.extend(["--patients-per-class", config["patients_per_class"]])
    if source_manifest:
        options.extend(["--patient-split", patient_split, "--source-manifest", source_manifest])
        if config["source_samples_per_class"]:
            options.extend(["--source-samples-per-class", config["source_samples_per_class"]])
    if args.allow_exclusions:
        options.append("--allow-exclusions")
    if args.largest_first:
        options.append("--largest-first")
    launch("preprocess.py", "--workspace", args.workspace, "--output", output,
           "--channels", channels, "--seed", args.seed, "--train-quota", config["train_quota"],
           "--test-quota", config["test_quota"], *options)
    return manifest


def paper_inputs(args):
    from data import fixed_cv_inputs, holdout
    import pandas as pd

    args.output.mkdir(parents=True, exist_ok=True)
    source, validation = fixed_cv_inputs(args.manifest, args.folds)
    train, test = holdout(args.manifest.parent, args.manifest)
    images = pd.concat([train, test], ignore_index=True)
    patients = images[["patient_id", "label", "split"]].drop_duplicates().sort_values("patient_id")
    expected = pd.read_csv(args.manifest.parent / "patient_split.csv",
                           dtype={"patient_id": str})[list(patients)].sort_values("patient_id")
    if not patients.reset_index(drop=True).equals(expected.reset_index(drop=True)):
        raise ValueError("The fixed hold-out manifest and patient allocation disagree.")
    missing = next((p for p in images.path if not Path(p).is_file()), None)
    if missing:
        raise FileNotFoundError(missing)
    if set(source.patient_id) != set(validation.patient_id):
        raise ValueError("Training and validation source patients differ.")
    groups = images.groupby(["split", "label"])
    counts = groups.patient_id.nunique().rename("patients").to_frame()
    for kind in ("original", "augmented"):
        counts[kind + "_slices"] = groups.kind.agg(lambda value: int(value.eq(kind).sum()))
    declared_path = args.manifest.parent / "split_counts.csv"
    if declared_path.is_file():
        declared = pd.read_csv(declared_path).set_index(["split", "label"])
        declared = declared.rename(columns={"assigned_patients": "patients"})
        if not counts.equals(declared[list(counts)].sort_index()):
            raise ValueError("The fixed hold-out manifest disagrees with split_counts.csv.")
    counts.reset_index().to_csv(args.output / "Table_02_fixed_holdout_counts.csv", index=False)
    validation.groupby(["fold", "label"]).size().rename("patients").to_csv(
        args.output / "cv_fold_counts.csv")
    pd.DataFrame([
        dict(model=name, patch_size=patch, encoder_layers=depth, hidden_dim=width,
             batch=args.batch, epochs=args.epochs, learning_rate=args.lr, optimizer="Adam",
             classifier="BN; 512/ReLU/dropout(0.5); 256/ReLU/dropout(0.5); 4 logits",
             backbone_frozen=True, loss="cross_entropy", weight_decay=0, amp=not args.fp32,
             imagenet_pretrained=not args.random_init)
        for name, patch, depth, width in (("vit_b_16", 16, 12, 768), ("vit_b_32", 32, 12, 768),
                                          ("vit_l_16", 16, 24, 1024), ("vit_l_32", 32, 24, 1024))
    ]).to_csv(args.output / "Table_03_ftvt_configuration.csv", index=False)
    print(f"Fixed inputs: {train.patient_id.nunique()} training patients ({len(train)} slices); "
          f"{test.patient_id.nunique()} test patients ({len(test)} slices).", flush=True)


def training_options(args):
    options = ["--workspace", args.workspace, "--seed", args.seed, "--epochs", args.epochs,
               "--batch", args.batch, "--full-micro-batch", args.full_micro_batch,
               "--lr", args.lr, "--backbone-lr", args.backbone_lr, "--workers", args.workers,
               "--device", "cuda", "--checkpoints", args.checkpoints]
    if args.fp32:
        options.append("--fp32")
    if args.random_init:
        options.append("--random-init")
    return options


def train_stage(args, task):
    options = training_options(args)
    if task in ("paper-holdout", "paper-ablation", "paper-cv", "paper-xai3"):
        stage = {"paper-holdout": "holdout", "paper-ablation": "ablation",
                 "paper-cv": "cv", "paper-xai3": "holdout"}[task]
        target = args.output / ("patient_cv" if stage == "cv" else "fixed_holdout")
        manifest = args.manifest
        if task == "paper-xai3":
            manifest = raw_data(args, 3, args.manifest)
            target = args.output / "matched_xai_3ch"
            options.extend(["--models", "vit_l_16"])
        elif args.models:
            options.extend(["--models", *args.models])
        if stage == "cv":
            options.extend(["--folds", args.folds])
        if args.smoke and task != "paper-xai3":
            options.extend(["--samples-per-class", 5 if stage == "cv" else 4])
        launch("run.py", stage, "--output", target, "--manifest", manifest, *options)
        return
    if task == "cv":
        if args.smoke:
            options.extend(["--samples-per-class", 6])
        if args.models:
            options.extend(["--models", *args.models])
        launch("run.py", "cv", "--output", args.output / "patient_cv", *options)
        return

    stage = "ablation" if task.startswith("ablation") else "holdout"
    if task == "legacy":
        target = args.output / "legacy"
        options.append("--monitor-test")
        if args.smoke:
            options.extend(["--samples-per-class", 4])
    else:
        channels = int(task[-1])
        target = args.output / f"rebuild_{channels}ch"
        options.extend(["--manifest", raw_data(args, channels)])
    if stage == "holdout" and args.models:
        options.extend(["--models", *args.models])
    launch("run.py", stage, "--output", target, *options)


def export_figures(args):
    exported = 0
    for name, channels in (("legacy", None), ("rebuild_1ch", 1), ("rebuild_3ch", 3)):
        root = args.output / name
        holdout = root / "holdout"
        if not any(holdout.glob("*/predictions.csv")):
            continue
        options = []
        if channels:
            options.extend(["--manifest", args.output / f"data_{channels}ch" / "manifest.csv"])
        if (holdout / "vit_l_16" / "model.pt").exists():
            options.extend(["--occlusion", "--include-errors"])
        launch("figures.py", "--workspace", args.workspace, "--runs", root,
               "--output", root / "figures", *options)
        exported += 1
    if not exported:
        raise ValueError("Run at least one hold-out stage before exporting its figures.")


def execute(args, stage):
    if stage in ("raw1", "raw3"):
        raw_data(args, int(stage[-1]))
    elif stage == "paper-inputs":
        paper_inputs(args)
    elif stage in TRAIN_STAGES or stage in ("cv", "paper-holdout", "paper-ablation", "paper-cv", "paper-xai3"):
        train_stage(args, stage)
    elif stage == "statistics":
        launch("statistics_from_oof.py", "--output", args.output / "patient_cv")
    elif stage == "figures":
        export_figures(args)
    elif stage == "paper-figures":
        from historical import workflow
        fixed = args.output / "fixed_holdout"
        output = fixed / "figures"
        options = ["--cv-curves", args.output / "patient_cv"]
        if (fixed / "holdout" / "vit_l_16" / "model.pt").is_file():
            options.extend(["--occlusion", "--include-errors"])
        launch("figures.py", "--workspace", args.workspace, "--runs", fixed, "--output", output,
               "--manifest", args.manifest, *options)
        workflow(output, fixed=True)
        xai = args.output / "matched_xai_3ch"
        if (xai / "holdout" / "vit_l_16" / "model.pt").is_file():
            launch("figures.py", "--workspace", args.workspace, "--runs", xai, "--output", xai / "figures",
                   "--manifest", args.output / "matched_data_3ch" / "manifest.csv", "--occlusion", "--include-errors")
    elif stage == "benchmark":
        options = ["--models", *args.benchmark_models] if args.benchmark_models else []
        launch("benchmark.py", "--output", args.output / "benchmark", "--devices", *args.benchmark_devices,
               "--threads", args.threads, "--warmup", 1 if args.smoke else args.warmup,
               "--repeats", 1 if args.smoke else args.repeats, *options)
    elif stage == "historical":
        output = args.output / "historical_figures"
        launch("historical.py", "--workspace", args.workspace, "--output", output)
        launch("figures.py", "--workspace", args.workspace, "--output", output, "--historical-curves")
    elif stage == "original":
        env = dict(os.environ, FTVT_GPU_DATA=str(args.workspace / "FTVTBreast" / "BreastData"),
                   FTVT_GPU_OUTPUT=str(args.output / "original_notebooks"),
                   FTVT_GPU_SMOKE="1" if args.smoke else "0", MPLBACKEND="Agg")
        launch("run_original_notebooks.py", env=env)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--workspace", type=Path, default=CODE.parents[1],
                        help="Directory containing FTVTBreast and the two source MRI cohorts")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, help="Fixed hold-out image manifest for paper stages")
    parser.add_argument("--folds", type=Path, help="Fixed training patient fold CSV for paper stages")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--full-micro-batch", type=int, default=4)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--fp32", action="store_true")
    parser.add_argument("--random-init", action="store_true")
    parser.add_argument("--allow-exclusions", action="store_true", help="Log unavailable cases and use remaining cases")
    parser.add_argument("--largest-first", action="store_true", help="Rank each patient's slices by tumour area")
    parser.add_argument("--checkpoints", choices=["all", "occlusion", "none"], default="occlusion")
    parser.add_argument("--models", nargs="+", choices=ALL, help="Model subset for an individual train or CV stage")
    parser.add_argument("--benchmark-models", nargs="+", choices=ALL)
    parser.add_argument("--benchmark-devices", nargs="+", choices=["cpu", "cuda"], default=["cpu", "cuda"])
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--smoke", action="store_true", help="Exercise all stages on small real-data subsets")
    args = parser.parse_args()
    if args.models and args.stage not in ("legacy", "holdout1", "holdout3", "cv", "paper-holdout", "paper-cv"):
        parser.error("--models is only available for an individual hold-out or CV run")
    if args.stage == "original" and (args.random_init or args.fp32 or args.epochs is not None):
        parser.error("Edit the original notebook's first code cell to change its training settings.")
    if args.smoke and args.epochs not in (None, 1):
        parser.error("Smoke runs must use one epoch.")
    if args.epochs is None:
        args.epochs = 1 if args.smoke else 32
    args.workspace, args.output = args.workspace.resolve(), args.output.resolve()
    if not (args.workspace / "FTVTBreast").is_dir():
        parser.error("--workspace must point to the base study directory containing FTVTBreast.")
    default_data = args.workspace / "FTVTBreast" / "preprocess-holdout-crop-augmented"
    args.manifest = (args.manifest or default_data / "manifest.csv").resolve()
    args.folds = (args.folds or args.manifest.parent / "patient_cv5_folds.csv").resolve()
    if args.stage == "paper" and args.checkpoints == "none":
        parser.error("The paper workflow requires the FTVT-L/16 checkpoint for the occlusion experiment.")
    if args.stage == "paper" and args.benchmark_models:
        parser.error("The paper workflow benchmarks all 11 architectures.")
    stages = {"all": FULL_STAGES, "paper": PAPER_STAGES}.get(args.stage, (args.stage,))
    for stage in stages:
        print(f"\n=== {stage} ===", flush=True)
        execute(args, stage)


if __name__ == "__main__":
    main()

