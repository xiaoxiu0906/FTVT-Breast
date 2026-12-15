"""Repeat four FTVT models with different seeds on the fixed BreastData split."""

import argparse
import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torchvision
from torch.utils.data import TensorDataset

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "GPU-complete"))
from data import FOLDERS, holdout
from evaluation import calculate
from models import DISPLAY, VITS, encoder, make_head
from run import atomic_csv, cached_features, fit, input_hash, limit_by_subtype, predictions, seed_all


MODEL_OF_INTEREST = "vit_l_16"
DEFAULT_SEEDS = (42, 43, 44, 45, 46)
PROTOCOL_VERSION = 2


def write_json(path, payload):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    temp.replace(path)


def lock_json(path, payload):
    if path.exists():
        if json.loads(path.read_text(encoding="utf-8")) != payload:
            raise ValueError(f"Configuration changed, choose a new output directory. {path}")
    else:
        write_json(path, payload)


def record_images(path, frame):
    identity = frame[["sample_id", "label"]].assign(sha256=frame.path.map(input_hash))
    if path.exists():
        prior = pd.read_csv(path, dtype={"sample_id": str}, keep_default_na=False)
        if not identity.equals(prior):
            raise ValueError(f"Image contents or order changed. {path}")
    else:
        atomic_csv(identity, path)


def head_dataset(features, rows):
    return TensorDataset(features, torch.tensor(rows.label.to_numpy()))


def fit_head(width, seed, train, target, args, device, out):
    out.mkdir(parents=True, exist_ok=True)
    seed_all(seed)
    settings = SimpleNamespace(seed=seed, lr=1e-4, epochs=args.epochs, batch=16, workers=0, amp=True)
    return fit(None, make_head(width), train, target, settings, device, progress=out)


def encode_images(model, frames, args, device, *, weights=None):
    seed_all(DEFAULT_SEEDS[0])
    net, width = encoder(model, weights=weights)
    net.requires_grad_(False)
    transform = weights.transforms() if weights is not None else None
    cfg = SimpleNamespace(batch=16, workers=0, amp=True)
    output = args.output / "features" / model
    output.mkdir(parents=True, exist_ok=True)
    features = {
        name: cached_features(output / f"{name}.pt", net, frame, model, cfg, device,
                              image_transform=transform)
        for name, frame in frames.items()
    }
    return width, features


def repeat(args, device):
    for split in ("Training", "Testing"):
        classes = {folder.name for folder in (args.data / split).iterdir() if folder.is_dir()}
        if classes != set(FOLDERS):
            raise ValueError(f"{split} must contain the four subtype folders {FOLDERS}.")
    train, test = holdout(args.data)
    for frame, name, expected in [(train, "training", 1600), (test, "testing", 400)]:
        if frame.label.value_counts().to_dict() != dict.fromkeys(range(4), expected):
            raise ValueError(f"The fixed {name} set requires {expected} images per subtype.")
    if args.smoke:
        train, test = (limit_by_subtype(frame, 8) for frame in (train, test))
    record_images(args.output / "training_images.csv", train)
    record_images(args.output / "test_images.csv", test)
    rows = []
    for model in args.models:
        print(f"=== {DISPLAY[model]} ===", flush=True)
        width, features = encode_images(model, {"training": train, "testing": test}, args, device)
        train_data = head_dataset(features["training"], train)
        test_data = head_dataset(features["testing"], test)
        for seed in args.seeds:
            folder = args.output / "holdout" / model / f"seed_{seed}"
            probs, _ = fit_head(width, seed, train_data, test_data, args, device, folder)
            frame = predictions(test.drop(columns="patient_id"), DISPLAY[model], probs).assign(seed=seed)
            metrics, subtypes, matrix = calculate(frame)
            atomic_csv(frame, folder / "predictions.csv")
            atomic_csv(subtypes, folder / "subtypes.csv")
            np.save(folder / "confusion.npy", matrix)
            per_run = dict(model=DISPLAY[model], seed=seed, **metrics)
            write_json(folder / "metrics.json", per_run)
            rows.append(per_run)
            print(f"{DISPLAY[model]} seed {seed}: accuracy={metrics['accuracy']:.4%}, "
                  f"macro-F1={metrics['macro_f1']:.4%}", flush=True)
        del features, train_data, test_data
    runs = pd.DataFrame(rows)
    atomic_csv(runs, args.output / "holdout_seed_metrics.csv")
    summary = runs.groupby("model")[["accuracy", "macro_f1"]].agg(["mean", "std"])
    summary.columns = ["_".join(col) for col in summary.columns]
    atomic_csv(summary.reset_index().sort_values("accuracy_mean", ascending=False),
               args.output / "holdout_summary.csv")
    by_seed = runs.pivot(index="seed", columns="model", values="accuracy")
    reference = DISPLAY[MODEL_OF_INTEREST]
    contrasts = by_seed.loc[:, by_seed.columns != reference].rsub(by_seed[reference], axis="index")
    atomic_csv((100 * contrasts).reset_index(), args.output / "l16_accuracy_difference_pp.csv")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path,
                        default=Path(__file__).resolve().parents[1] / "BreastData")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--seeds", nargs="+", type=int, default=list(DEFAULT_SEEDS))
    parser.add_argument("--smoke", action="store_true", help="Check L/16 and L/32 for one epoch on eight slices per subtype.")
    args = parser.parse_args()
    if len(args.seeds) < 2 or len(set(args.seeds)) != len(args.seeds) or any(
            not 0 <= seed <= 2**32 - 1 for seed in args.seeds):
        parser.error("Use at least two distinct seeds in [0, 2**32 - 1].")
    if not torch.cuda.is_available():
        parser.error("CUDA is required for the registered AMP protocol.")
    args.epochs = 1 if args.smoke else 32
    args.models = ("vit_l_16", "vit_l_32") if args.smoke else VITS
    args.output.mkdir(parents=True, exist_ok=True)
    lock_json(args.output / "protocol.json", dict(
        version=PROTOCOL_VERSION, smoke=args.smoke, epochs=args.epochs, batch=16, amp=True,
        data=str(args.data.resolve()), models=list(args.models), model_of_interest=MODEL_OF_INTEREST,
        seeds=args.seeds, learning_rate=1e-4, dropout=0.5,
        torch=str(torch.__version__), torchvision=torchvision.__version__,
        device=torch.cuda.get_device_name(),
    ))
    repeat(args, torch.device("cuda"))


if __name__ == "__main__":
    main()
