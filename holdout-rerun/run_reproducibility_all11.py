"""Repeat the paper's 11 models on the fixed BreastData Training/Testing split."""

import argparse
import gc
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import timm
import torch
import torchvision
from torch import nn

from run_ftvt_confirmatory import (
    DEFAULT_SEEDS, encode_images, fit_head, head_dataset, lock_json, record_images, write_json,
)
from data import FOLDERS, Images, holdout
from evaluation import calculate
from models import ALL, DISPLAY, VITS, encoder, make_head
from run import atomic_csv, fit, limit_by_subtype, predictions, seed_all


SWIN = "swin_tiny_patch4_window7_224.ms_in1k"
L16_SWAG = torchvision.models.ViT_L_16_Weights.IMAGENET1K_SWAG_LINEAR_V1
L16_TRANSFORM_MODELS = ("convnext_base", "swin_t", "hybrid")
METRICS = ("accuracy", "macro_precision", "macro_recall", "macro_f1")
SUBTYPE_METRICS = ("ovr_accuracy", "precision", "recall", "f1", "specificity")
RUN_FILES = ("latest.pt", "history.csv", "predictions.csv", "subtypes.csv", "confusion.npy")


def image_input(model, frame):
    dataset = Images(frame, model)
    # The three extra benchmark models shared the L/16 transform in the notebook.
    if model in L16_TRANSFORM_MODELS:
        dataset.transform = torchvision.models.ViT_L_16_Weights.DEFAULT.transforms()
    return dataset


def image_model(model, pretrained=True):
    if model == "swin_t":
        net = timm.create_model(SWIN, pretrained=pretrained)
        width = net.num_features
        net.head.fc = nn.Identity()  # Keep the timm pooling layer.
    else:
        net, width = encoder(model, pretrained=pretrained)
    net.requires_grad_(model == "hybrid")
    return net, make_head(width)


def save_run(folder, model, seed, test, probabilities):
    frame = predictions(test.drop(columns="patient_id"), DISPLAY[model], probabilities).assign(
        seed=seed
    )
    metrics, subtypes, matrix = calculate(frame)
    atomic_csv(frame, folder / "predictions.csv")
    atomic_csv(subtypes, folder / "subtypes.csv")
    np.save(folder / "confusion.npy", matrix)
    row = dict(model=DISPLAY[model], seed=seed, **metrics)
    write_json(folder / "metrics.json", row)
    print(f"{DISPLAY[model]} seed {seed}: accuracy={metrics['accuracy']:.4%}, "
          f"macro-F1={metrics['macro_f1']:.4%}", flush=True)


def run_directory(args, model, seed):
    return args.output / "holdout" / model / f"seed_{seed}"


def finished(folder):
    return (folder / "metrics.json").is_file() and all(
        (folder / name).is_file() for name in RUN_FILES
    )


def summarize(args):
    rows = []
    subtype_rows = []
    for model in ALL:
        for seed in args.seeds:
            folder = run_directory(args, model, seed)
            if finished(folder):
                row = json.loads((folder / "metrics.json").read_text(encoding="utf-8"))
                if (row["model"], row["seed"]) != (DISPLAY[model], seed):
                    raise ValueError(f"Stored result identity does not match {folder}.")
                rows.append(row)
                subtype_rows.append(pd.read_csv(folder / "subtypes.csv").assign(
                    model=DISPLAY[model], seed=seed
                ))
    if not rows:
        return
    runs = pd.DataFrame(rows)
    atomic_csv(runs, args.output / "holdout_seed_metrics.csv")
    by_model = runs.groupby("model", sort=False)
    summary = by_model[list(METRICS)].agg(["mean", "std"])
    summary.columns = ["_".join(col) for col in summary.columns]
    summary["runs_done"] = by_model.size()
    summary["runs_expected"] = len(args.seeds)
    summary = summary.reset_index().sort_values("accuracy_mean", ascending=False)
    atomic_csv(summary, args.output / "holdout_summary.csv")
    subtype_runs = pd.concat(subtype_rows, ignore_index=True)
    atomic_csv(subtype_runs, args.output / "subtype_seed_metrics.csv")
    by_subtype = subtype_runs.groupby(["model", "subtype"], sort=False)
    subtype_summary = by_subtype[list(SUBTYPE_METRICS)].agg(["mean", "std"])
    subtype_summary.columns = ["_".join(col) for col in subtype_summary.columns]
    subtype_summary["runs_done"] = by_subtype.size()
    subtype_summary["runs_expected"] = len(args.seeds)
    atomic_csv(subtype_summary.reset_index(), args.output / "subtype_summary.csv")
    if not args.smoke and len(rows) == len(ALL) * len(args.seeds):
        table = summary[["model"]].copy()
        table[["acc_mean", "acc_sd", "mf_mean", "mf_sd"]] = 100 * summary[
            ["accuracy_mean", "accuracy_std", "macro_f1_mean", "macro_f1_std"]
        ]
        atomic_csv(table, args.output / "Table12_reproducibility.csv")


def run_experiment(args, device):
    for split in ("Training", "Testing"):
        classes = {folder.name for folder in (args.data / split).iterdir() if folder.is_dir()}
        if classes != set(FOLDERS):
            raise ValueError(f"{split} must contain the four subtype folders {FOLDERS}.")
    train, test = holdout(args.data)
    for frame, expected in ((train, 1600), (test, 400)):
        if frame.label.value_counts().to_dict() != dict.fromkeys(range(4), expected):
            raise ValueError(f"Expected {expected} slices per subtype in the fixed partition.")
    if args.smoke:
        train, test = (limit_by_subtype(frame, 8) for frame in (train, test))
    record_images(args.output / "training_images.csv", train)
    record_images(args.output / "test_images.csv", test)

    for model in args.models:
        pending = [seed for seed in args.seeds if not finished(run_directory(args, model, seed))]
        if not pending:
            continue
        print(f"=== {DISPLAY[model]} ===", flush=True)
        if model in VITS:
            weights = L16_SWAG if model == "vit_l_16" and args.l16_weights == "swag-linear" else None
            width, features = encode_images(model, {"training": train, "testing": test},
                                            args, device, weights=weights)
            train_data = head_dataset(features["training"], train)
            test_data = head_dataset(features["testing"], test)
            del features
        else:
            train_data, test_data = (image_input(model, frame) for frame in (train, test))
        for seed in pending:
            folder = run_directory(args, model, seed)
            folder.mkdir(parents=True, exist_ok=True)
            if model in VITS:
                probabilities, _ = fit_head(width, seed, train_data, test_data, args, device, folder)
            else:
                seed_all(seed)
                net, head = image_model(model)
                settings = SimpleNamespace(seed=seed, lr=1e-4, epochs=args.epochs, batch=16,
                                           workers=0, amp=True, checkpoint_interval=4)
                micro_batch = args.hybrid_micro_batch if model == "hybrid" else 16
                probabilities, _ = fit(net, head, train_data, test_data, settings, device,
                                       micro_batch=micro_batch, progress=folder)
                del net, head
            save_run(folder, model, seed, test, probabilities)
            summarize(args)
        del train_data, test_data
        gc.collect()
        torch.cuda.empty_cache()
    summarize(args)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    parser.add_argument("--data", type=Path, default=root.parent / "BreastData")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=list(DEFAULT_SEEDS))
    parser.add_argument("--models", choices=ALL, nargs="+", default=list(ALL),
                        help="Run a subset in this invocation. By default all 11 are run.")
    parser.add_argument("--hybrid-micro-batch", type=int, choices=(2, 4, 8, 16), default=16,
                        help="Hybrid batch size before gradient accumulation to an effective batch of 16.")
    parser.add_argument("--l16-weights", choices=("default", "swag-linear"), default="default",
                        help="Optional ImageNet-1K SWAG linear weights for L/16. Use a new output directory.")
    parser.add_argument("--smoke", action="store_true",
                        help="One epoch, eight training and eight test images per class.")
    args = parser.parse_args()
    if len(args.seeds) < 2 or len(set(args.seeds)) != len(args.seeds) or any(
            not 0 <= seed <= 2**32 - 1 for seed in args.seeds):
        parser.error("Use at least two distinct seeds in [0, 2**32 - 1].")
    if len(set(args.models)) != len(args.models):
        parser.error("Each model can appear only once in --models.")
    if not torch.cuda.is_available():
        parser.error("CUDA is required for this AMP protocol.")
    args.epochs = 1 if args.smoke else 32
    args.output.mkdir(parents=True, exist_ok=True)
    protocol = dict(
        version=1, smoke=args.smoke, epochs=args.epochs, batch=16, amp=True,
        data=str(args.data.resolve()), models=list(ALL), seeds=args.seeds,
        learning_rate=1e-4, dropout=0.5, hybrid_micro_batch=args.hybrid_micro_batch,
        frozen_vits="eval feature cache", frozen_baselines="train-mode image forward",
        hybrid="end-to-end training", swin=SWIN, l16_transform_models=list(L16_TRANSFORM_MODELS),
        torch=str(torch.__version__), torchvision=torchvision.__version__, timm=timm.__version__,
        device=torch.cuda.get_device_name(),
    )
    if args.l16_weights == "swag-linear":
        protocol["l16_weights"] = L16_SWAG.name
    lock_json(args.output / "protocol.json", protocol)
    run_experiment(args, torch.device("cuda"))


if __name__ == "__main__":
    main()
