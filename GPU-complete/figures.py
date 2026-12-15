"""Export editable-vector and 300-dpi figures from the experiment artefacts."""
import argparse
import json
from pathlib import Path
import re

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image
import torch
from torch import nn
from sklearn.metrics import roc_curve, auc

from data import Images, LABELS, holdout
from models import DISPLAY, VITS, build


def save(fig, output, stem):
    fig.savefig(output / (stem + ".png"), dpi=300, bbox_inches="tight", facecolor="white")
    fig.savefig(output / (stem + ".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(fig)


def notebook_history(notebook):
    cells = json.loads(notebook.read_text(encoding="utf8"))["cells"]
    regex = r"Epoch:\s*(\d+)\s*\| train_loss: ([\d.]+) \| train_acc: ([\d.]+) \| test_loss: ([\d.]+) \| test_acc: ([\d.]+)"
    history = {}
    for model, cell in zip(VITS, [7, 15, 31, 23]):
        data = "\n".join("".join(o.get("text", [])) for o in cells[cell]["outputs"])
        frame = pd.DataFrame(re.findall(regex, data), columns=[
            "epoch", "train_loss", "train_accuracy", "test_loss", "test_accuracy"]).astype(float)
        if frame.epoch.tolist() != list(range(1, 33)):
            raise ValueError(f"Missing or duplicate notebook epochs for {model}")
        history[model] = frame
    return history


def training_curves(histories, output, evaluation_label="Testing"):
    fig, axes = plt.subplots(4, 2, figsize=(9, 11), layout="constrained")
    for row, (name, frame) in enumerate(histories.items()):
        for col, metric in enumerate(("loss", "accuracy")):
            ax = axes[row, col]
            ax.plot(frame.epoch, frame[f"train_{metric}"], color="#185678", label="Training")
            observed = frame.dropna(subset=[f"test_{metric}"])
            ax.plot(observed.epoch, observed[f"test_{metric}"], color="#a84e00",
                    marker="." if len(observed) == 1 else None, label=evaluation_label)
            panel = chr(97 + row * 2 + col)
            ax.set(title=f"({panel}) {DISPLAY[name]}", xlabel="Epoch", ylabel=metric.title())
            ax.grid(alpha=.2)
            if row == 0:
                ax.legend(frameon=False)
    save(fig, output, "Figure_04_training_curves")


def confusion(matrices, output):
    fig, axes = plt.subplots(2, 2, figsize=(9, 8), layout="constrained")
    top = max(m.max() for m in matrices.values())
    for n, ((model, matrix), ax) in enumerate(zip(matrices.items(), axes.flat)):
        im = ax.imshow(matrix, cmap="Blues", vmin=0, vmax=top)
        for (i, j), count in np.ndenumerate(matrix):
            ax.text(j, i, f"{count:d}", ha="center", va="center",
                    color="white" if count > top * .55 else "#142a38")
        tick = ["HER2+", "Luminal A", "Luminal B", "TNBC"]
        ax.set(xticks=range(4), yticks=range(4), xticklabels=tick, yticklabels=tick,
               xlabel="Predicted subtype", ylabel="Reference subtype", title=f"({chr(97+n)}) {DISPLAY[model]}")
        ax.tick_params(axis="x", labelrotation=20)
    fig.colorbar(im, ax=axes, label="Slices", shrink=.85)
    save(fig, output, "Figure_05_confusion")


def samples(frame, output):
    fig, axes = plt.subplots(2, 2, figsize=(6, 6), layout="constrained")
    for i, ax in zip([1, 2, 0, 3], axes.flat):
        row = frame[frame.label.eq(i)].iloc[0]
        with Image.open(row.path) as source:
            ax.imshow(source.convert("L"), cmap="gray", vmin=0, vmax=255)
        ax.set_title(LABELS[i])
        ax.axis("off")
    save(fig, output, "Figure_02_examples")


def preprocessing_diagram(manifest, output):
    count_file = manifest.parent / "Table_02_holdout_counts.csv"
    if not count_file.is_file():
        count_file = manifest.parent / "split_counts.csv"
    counts = pd.read_csv(count_file).rename(columns={
        "original_slices": "original", "augmented_slices": "augmented"})
    config = json.loads((manifest.parent / "preprocess_config.json").read_text(encoding="utf8"))
    channels = config.get("channels", 1)
    fig, axes = plt.subplots(1, 2, figsize=(10, 5), layout="constrained")
    for split, ax in zip(("Training", "Testing"), axes):
        rows = counts.loc[counts.split.eq(split)]
        ax.set(xlim=(0, 1), ylim=(0, 1), title=split)
        ax.axis("off")
        lines = [
            f"{rows.assigned_patients.sum():,} patients assigned",
            f"{rows.represented_patients.sum():,} represented by eligible slices",
            f"{rows.original.sum():,} original tumour-bearing slices",
            "Single-phase tumour ROI, 224 × 224 px" if channels == 1
            else "Three-channel tumour ROI, 224 × 224 px",
            f"{rows.augmented.sum():,} augmented copies",
        ]
        for i, line in enumerate(lines):
            y = 0.88 - i * 0.18
            ax.text(0.5, y, line, ha="center", va="center", fontsize=10,
                    bbox=dict(boxstyle="round,pad=.45", fc="#eef5fa", ec="#5c809a"))
            if i < len(lines) - 1:
                ax.annotate("", (0.50, y-0.135), (0.50, y-0.049),
                            arrowprops=dict(arrowstyle="-|>", color="#315369"))
    fig.suptitle("Hold-out preprocessing after patient-level stratification")
    save(fig, output, "Figure_03_preprocessing")


@torch.inference_mode()
def occlusion(checkpoint, test, saved, output, device, batch=8, include_errors=False):
    data = torch.load(checkpoint, weights_only=True, map_location="cpu")
    net, head = build(data["model"], data["variant"], False)
    net.load_state_dict(data["encoder"])
    head.load_state_dict(data["head"])
    model = nn.Sequential(net, head).eval().to(device)
    use_amp = data.get("amp", False) and device.type == "cuda"

    def probabilities(images):
        with torch.autocast(device_type=device.type, enabled=use_amp):
            return model(images).float().softmax(1)

    joined = test.merge(saved[["sample_id", "label", "prediction"]], on=["sample_id", "label"],
                        how="inner", validate="one_to_one")
    if len(joined) != len(test):
        raise ValueError("The saved predictions must match the evaluation manifest")
    n_rows = 4 if include_errors else 2
    fig, axes = plt.subplots(n_rows, 4, figsize=(12, n_rows * 2.8), layout="constrained")
    selections = []
    heat = None
    for i in range(4):
        for block in range(n_rows // 2):
            raw_ax, map_ax = axes[2*block:2*block+2, i]
            raw_ax.axis("off")
            map_ax.axis("off")
            rows = joined.loc[joined.label.eq(i) & (joined.prediction.eq(i) == (block == 0))]
            if rows.empty:
                raw_ax.set_title(f"{LABELS[i]} (no eligible case)")
                continue
            sample = rows.sort_values("sample_id").iloc[[0]]
            x, _ = Images(sample, data["model"])[0]
            x = x.to(device)
            prob = probabilities(x[None])[0, i].item()
            blocks = [(y, x0) for y in range(0, 224, 32) for x0 in range(0, 224, 32)]
            values = []
            mean = x.mean(dim=(1, 2), keepdim=True)
            for offset in range(0, len(blocks), batch):
                group = blocks[offset:offset+batch]
                masked = x.repeat(len(group), 1, 1, 1)
                for j, (y, x0) in enumerate(group):
                    masked[j, :, y:y+32, x0:x0+32] = mean
                values.extend((prob - probabilities(masked)[:, i]).cpu().tolist())
            mean_rgb = np.array([.485, .456, .406])
            std_rgb = np.array([.229, .224, .225])
            display = (x.cpu().numpy().transpose(1, 2, 0) * std_rgb + mean_rgb).clip(0, 1)
            raw_ax.imshow(display)
            raw_ax.set_title(f"{LABELS[i]} ({'correct' if block == 0 else 'error'})")
            map_ax.imshow(display)
            heat = map_ax.imshow(np.reshape(values, (7, 7)), cmap="coolwarm", vmin=-1, vmax=1,
                                 extent=(-.5, 223.5, 223.5, -.5), alpha=.55, interpolation="nearest")
            for (y, x0), value in zip(blocks, values):
                selections.append(dict(sample_id=sample.sample_id.item(), label=i,
                                       predicted=sample.prediction.item(),
                                       reference_probability=prob, y=y, x=x0, probability_drop=value))
    if heat is None:
        raise ValueError("No examples available for occlusion")
    fig.colorbar(heat, ax=axes, label="True-class probability drop", shrink=.65)
    pd.DataFrame(selections).to_csv(output / "occlusion_patches.csv", index=False)
    save(fig, output, "Figure_06_occlusion")


def roc_plot(frame, output):
    fig, ax = plt.subplots(figsize=(5.5, 4.5), layout="constrained")
    for i, name in enumerate(LABELS):
        fpr, tpr, _ = roc_curve(frame.label.eq(i), frame[f"p{i}"])
        ax.plot(fpr, tpr, label=f"{name} (AUC {auc(fpr, tpr):.3f})")
    ax.plot([0, 1], [0, 1], "--", color=".6")
    ax.set(xlabel="False-positive rate", ylabel="True-positive rate")
    ax.legend(frameon=False, loc="lower right")
    save(fig, output, "ROC_one_vs_rest")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--runs", type=Path)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--historical-curves", action="store_true")
    parser.add_argument("--cv-curves", type=Path, help="Plot fold 1 training/validation curves from this CV output")
    parser.add_argument("--occlusion", action="store_true")
    parser.add_argument("--include-errors", action="store_true")
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--occlusion-batch", type=int, default=8)
    args = parser.parse_args()
    if args.occlusion_batch < 1:
        parser.error("The occlusion batch size must be positive.")
    args.output.mkdir(parents=True, exist_ok=True)
    if args.historical_curves:
        histories = notebook_history(args.workspace / "FTVTBreast" / "FTVT2.ipynb")
        pd.concat([f.assign(model=m) for m, f in histories.items()]).to_csv(
            args.output / "historical_epoch_logs.csv", index=False)
        training_curves(histories, args.output)
    if args.cv_curves:
        histories = {}
        for model in ("vit_b_16", "vit_b_32", "vit_l_32", "vit_l_16"):
            path = args.cv_curves / "cv" / model / "fold_1_history.csv"
            if not path.is_file():
                parser.error(f"Missing fold 1 history: {path}")
            histories[model] = pd.read_csv(path)
        training_curves(histories, args.output, "Validation (fold 1)")
    if args.runs:
        root = args.runs / "holdout"
        available = [m for m in VITS if (root / m / "predictions.csv").exists()]
        if available:
            if not args.cv_curves:
                training_curves({m: pd.read_csv(root / m / "history.csv") for m in available}, args.output)
            confusion({m: np.load(root / m / "confusion.npy") for m in available}, args.output)
        _, test = holdout(args.workspace / "FTVTBreast" / "BreastData", args.manifest)
        samples(test, args.output)
        if args.manifest and any((args.manifest.parent / name).is_file() for name in
                                 ("Table_02_holdout_counts.csv", "split_counts.csv")):
            preprocessing_diagram(args.manifest, args.output)
        if (root / "vit_l_16" / "predictions.csv").is_file():
            saved = pd.read_csv(root / "vit_l_16" / "predictions.csv")
            roc_plot(saved, args.output)
            if args.occlusion:
                if args.device == "cuda" and not torch.cuda.is_available():
                    parser.error("CUDA is unavailable in this Python environment.")
                device = torch.device(args.device)
                # Development runs intentionally use a subset of the input manifest.
                test = test[test.sample_id.isin(saved.sample_id)]
                occlusion(root / "vit_l_16" / "model.pt", test, saved, args.output, device,
                          batch=args.occlusion_batch, include_errors=args.include_errors)
        elif args.occlusion:
            parser.error("Occlusion requires a completed FTVT-L/16 holdout run.")

