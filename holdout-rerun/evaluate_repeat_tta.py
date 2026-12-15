"""Compare trained checkpoints with the same single-model horizontal-flip inference."""

import argparse
import gc
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pandas as pd
import torch
import torchvision
from torch import nn
from torch.utils.data import TensorDataset
from torchvision import transforms

from run_reproducibility_all11 import (
    ALL, DISPLAY, L16_SWAG, VITS, finished, image_input, image_model, lock_json, record_images,
)
from data import holdout
from evaluation import calculate
from models import encoder, make_head
from run import atomic_csv, autocast, cached_features, input_hash, limit_by_subtype, loader, predictions


PROB_COLS = [f"p{i}" for i in range(4)]
METRICS = ("accuracy", "macro_f1")


@torch.inference_mode()
def forward_probabilities(model, dataset, device, amp):
    model.eval().to(device)
    batches = []
    for inputs, _ in loader(dataset, 16, pin_memory=device.type == "cuda"):
        with autocast(device, amp):
            logits = model(inputs.to(device, non_blocking=True))
        batches.append(logits.float().softmax(1).cpu().numpy())
    return np.concatenate(batches)


def read_original(folder, test):
    original = pd.read_csv(folder / "predictions.csv")
    if not original[["sample_id", "label"]].equals(test[["sample_id", "label"]]):
        raise ValueError(f"Stored predictions do not match the evaluated images. {folder}")
    probabilities = original[PROB_COLS].to_numpy(dtype=np.float32)
    if not np.array_equal(probabilities.argmax(1), original.prediction.to_numpy()):
        raise ValueError(f"Stored predictions do not match their probabilities. {folder}")
    return original, probabilities


def evaluate_model(args, model, available, test, cfg, device, *, weights=None):
    flipped = image_input(model, test)
    if weights is not None:
        flipped.transform = weights.transforms()
    flipped.transform = transforms.Compose([
        transforms.Lambda(transforms.functional.hflip),
        flipped.transform,
    ])
    if model in VITS:
        backbone, width = encoder(model, weights=weights)
        path = args.output / "features" / f"{model}_flip.pt"
        path.parent.mkdir(exist_ok=True)
        features = cached_features(path, backbone, test, model, cfg, device,
                                   image_transform=flipped.transform)
        flipped = TensorDataset(features, torch.tensor(test.label.to_numpy()))
        del backbone
    for seed, folder in available:
        original, original_probs = read_original(folder, test)
        state = torch.load(folder / "latest.pt", map_location="cpu", weights_only=True)
        if model in VITS:
            fitted = make_head(width)
        else:
            net, head = image_model(model, pretrained=False)
            fitted = nn.Sequential(net, head)
        fitted.load_state_dict(state["model"])
        del state
        flip_probs = forward_probabilities(fitted, flipped, device, cfg.amp)
        del fitted
        averaged = (original_probs + flip_probs) / 2
        result = predictions(test.drop(columns="patient_id"), DISPLAY[model], averaged).assign(seed=seed)
        original_metrics, _, _ = calculate(original)
        metrics, subtypes, matrix = calculate(result)
        out = args.output / "holdout" / model / f"seed_{seed}"
        out.mkdir(parents=True, exist_ok=True)
        atomic_csv(result, out / "predictions.csv")
        atomic_csv(subtypes, out / "subtypes.csv")
        np.save(out / "confusion.npy", matrix)
        row = dict(model=DISPLAY[model], seed=seed,
                   **{key: metrics[key] for key in METRICS},
                   **{f"{key}_default": original_metrics[key] for key in METRICS})
        print(f"{DISPLAY[model]} seed {seed}: {row['accuracy_default']:.4%} -> "
              f"{row['accuracy']:.4%}", flush=True)
        yield row
    gc.collect()
    torch.cuda.empty_cache()


def evaluate(args, protocol, device):
    _, test = holdout(args.data)
    if protocol["smoke"]:
        test = limit_by_subtype(test, 8)
    if not (args.source / "test_images.csv").is_file():
        raise FileNotFoundError(args.source / "test_images.csv")
    record_images(args.source / "test_images.csv", test)
    record_images(args.output / "test_images.csv", test)
    seeds = protocol["seeds"]
    registered = {
        model: [(seed, args.source / "holdout" / model / f"seed_{seed}") for seed in seeds]
        for model in args.models
    }
    available = {model: [(seed, folder) for seed, folder in paths if finished(folder)]
                 for model, paths in registered.items()}
    if not any(available.values()):
        raise ValueError("No completed checkpoints were found for the requested models.")
    lock_json(args.output / "protocol.json", dict(
        version=1, source=str(args.source.resolve()), source_protocol_sha256=input_hash(
            args.source / "protocol.json"
        ), amp=protocol["amp"], smoke=protocol["smoke"], seeds=seeds,
        policy="Equal probability average of the default view and the horizontal flip",
        torch=str(torch.__version__), torchvision=torchvision.__version__,
    ))
    cfg = SimpleNamespace(batch=16, workers=0, amp=protocol["amp"])
    rows = []
    for model, checkpoints in available.items():
        if checkpoints:
            weights = L16_SWAG if model == "vit_l_16" and protocol.get("l16_weights") == L16_SWAG.name else None
            rows.extend(evaluate_model(args, model, checkpoints, test, cfg, device, weights=weights))
    runs = pd.DataFrame(rows)
    for key in METRICS:
        runs[f"{key}_gain_pp"] = 100 * (runs[key] - runs[f"{key}_default"])
    seed_metrics = args.output / "holdout_seed_metrics.csv"
    if seed_metrics.is_file():
        runs = pd.concat([pd.read_csv(seed_metrics), runs], ignore_index=True)
        runs = runs.drop_duplicates(["model", "seed"], keep="last")
    atomic_csv(runs, seed_metrics)
    by_model = runs.groupby("model", sort=False)
    summary = by_model[list(METRICS)].agg(["mean", "std"])
    summary.columns = ["_".join(col) for col in summary.columns]
    for key in METRICS:
        summary[f"{key}_gain_pp"] = by_model[f"{key}_gain_pp"].mean()
    summary["runs_done"] = by_model.size()
    summary["runs_expected"] = len(seeds)
    summary["complete"] = summary.runs_done.eq(len(seeds))
    atomic_csv(summary.reset_index().sort_values(["complete", "accuracy_mean"], ascending=False),
               args.output / "holdout_summary.csv")
    for model, checkpoints in available.items():
        if len(checkpoints) < len(seeds):
            print(f"{DISPLAY[model]}: {len(checkpoints)}/{len(seeds)} completed checkpoints.", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    root = Path(__file__).resolve().parent
    parser.add_argument("--data", type=Path, default=root.parent / "BreastData")
    parser.add_argument("--source", type=Path, default=root / "ftvt-repeat-all11")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", choices=ALL, nargs="+", default=list(ALL))
    args = parser.parse_args()
    if args.output.resolve() == args.source.resolve():
        parser.error("Use a separate output directory for TTA.")
    if len(set(args.models)) != len(args.models):
        parser.error("Each model can appear only once in --models.")
    protocol = json.loads((args.source / "protocol.json").read_text(encoding="utf-8"))
    if protocol.get("inference_views", 1) != 1:
        parser.error("The source already predicts from multiple views.")
    if Path(protocol["data"]) != args.data.resolve():
        parser.error("Use the same BreastData path recorded by the source experiment.")
    if not torch.cuda.is_available():
        parser.error("CUDA is required to match the original mixed-precision protocol.")
    args.output.mkdir(parents=True, exist_ok=True)
    evaluate(args, protocol, torch.device("cuda"))


if __name__ == "__main__":
    main()
