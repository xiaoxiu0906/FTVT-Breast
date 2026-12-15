"""Train, evaluate and record FTVT experiments from the workspace inputs."""
import argparse
import gc
import hashlib
import json
import os
from pathlib import Path
import random

import numpy as np
import pandas as pd
import torch
import torchvision
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from data import Images, all_data, cv_assignments, fixed_cv_inputs, holdout, labels_from_xlsx
from evaluation import calculate, clustered_accuracy, summarize_cv
from models import ABLATIONS, ALL, CV, VITS, build, checkpoint_vit_blocks, make_head


def seed_all(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def loader(dataset, batch, shuffle=False, seed=42, workers=0, pin_memory=False):
    # BatchNorm requires at least two observations per training batch.
    if shuffle and (len(dataset) < 2 or batch < 2):
        raise ValueError("BatchNorm training requires at least two examples per batch")
    return DataLoader(dataset, batch_size=batch, shuffle=shuffle,
                      drop_last=shuffle and len(dataset) % batch == 1,
                      num_workers=workers, pin_memory=pin_memory, persistent_workers=workers > 0,
                      generator=torch.Generator().manual_seed(seed))


def autocast(device, amp):
    return torch.autocast(device_type=device.type, enabled=device.type == "cuda" and amp)


def encode(net, frame, name, args, device, *, image_transform=None):
    net.eval().to(device)
    dataset = Images(frame, name)
    if image_transform is not None:
        dataset.transform = image_transform
    features = []
    with torch.inference_mode():
        for images, _ in loader(dataset, args.batch, workers=args.workers,
                                pin_memory=device.type == "cuda"):
            with autocast(device, args.amp):
                features.append(net(images.to(device, non_blocking=True)).float().cpu())
    return torch.cat(features)


def fit(net, head, train, test, args, device, monitor_test=False, fold_seed=None,
        micro_batch=None, progress=None):
    seed = args.seed if fold_seed is None else fold_seed
    head.to(device)
    fitted = head if net is None else nn.Sequential(net.to(device), head)
    params = [p for p in fitted.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=args.lr, foreach=None if net is None else False)
    use_cuda = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_cuda and args.amp)
    micro_batch = args.batch if micro_batch is None else micro_batch
    accumulate = args.batch // micro_batch
    train_loader = loader(train, micro_batch, True, seed, args.workers, pin_memory=use_cuda)
    test_loader = loader(test, args.batch, workers=args.workers, pin_memory=use_cuda)
    loss_fn = nn.CrossEntropyLoss()
    history = []
    checkpoint = progress / "latest.pt"
    first_epoch = 1
    if checkpoint.exists():
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        fitted.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        torch.set_rng_state(state["torch_rng"])
        if use_cuda:
            torch.cuda.set_rng_state(state["cuda_rng"], device)
        train_loader.generator.set_state(state["loader_rng"])
        history = state["history"]
        first_epoch = len(history) + 1
        del state
        print(f"{progress}: restored epoch {first_epoch - 1}/{args.epochs}", flush=True)

    def measure(dataloader, training):
        fitted.train(training)
        loss_sum = torch.zeros((), device=device)
        correct = torch.zeros((), device=device, dtype=torch.long)
        total = group_samples = 0
        probabilities = []
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            for step, (x, y) in enumerate(dataloader, 1):
                x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
                count = len(y)
                with autocast(device, args.amp):
                    logits = fitted(x)
                    loss = loss_fn(logits, y)
                if training:
                    # Weight partial accumulation groups by their actual sample counts.
                    backward_loss = loss if accumulate == 1 else loss * count
                    scaler.scale(backward_loss).backward()
                    group_samples += count
                    if step % accumulate == 0 or step == len(dataloader):
                        if accumulate > 1:
                            scaler.unscale_(optimizer)
                            for param in params:
                                if param.grad is not None:
                                    param.grad.div_(group_samples)
                        scaler.step(optimizer)
                        scaler.update()
                        optimizer.zero_grad(set_to_none=True)
                        group_samples = 0
                else:
                    probabilities.append(logits.float().softmax(1).cpu().numpy())
                total += count
                loss_sum.add_(loss.detach() * count)
                correct.add_(logits.detach().argmax(1).eq(y).sum())
                if training and step % 100 == 0 and len(dataloader) >= 200:
                    print(f"  epoch {epoch}/{args.epochs}, batch {step}/{len(dataloader)}", flush=True)
        average = (loss_sum / total).item()
        if not np.isfinite(average):
            raise RuntimeError("Non-finite loss; review the data or retry this run with --fp32.")
        return average, correct.item() / total, probabilities

    for epoch in range(first_epoch, args.epochs + 1):
        loss, accuracy, _ = measure(train_loader, True)
        row = dict(epoch=epoch, train_loss=loss, train_accuracy=accuracy)
        if monitor_test or epoch == args.epochs:
            test_loss, test_accuracy, probabilities = measure(test_loader, False)
            row.update(test_loss=test_loss, test_accuracy=test_accuracy)
        history.append(row)
        # Save end-to-end state less frequently, as it includes all optimizer tensors.
        checkpoint_interval = 1 if net is None else args.checkpoint_interval
        if epoch == 1 or epoch == args.epochs or epoch % checkpoint_interval == 0:
            atomic_torch(dict(model=fitted.state_dict(), optimizer=optimizer.state_dict(),
                              scaler=scaler.state_dict(), history=history,
                              torch_rng=torch.get_rng_state(),
                              cuda_rng=torch.cuda.get_rng_state(device) if use_cuda else None,
                              loader_rng=train_loader.generator.get_state()), checkpoint)
        atomic_csv(pd.DataFrame(history), progress / "history.csv")
        print(f"{progress.name} epoch {epoch:02d}/{args.epochs}: "
              f"loss={loss:.4f}, accuracy={accuracy:.4f}", flush=True)
    if first_epoch > args.epochs:
        _, _, probabilities = measure(test_loader, False)
    return np.concatenate(probabilities), pd.DataFrame(history)


def predictions(frame, model, probabilities):
    rows = frame.drop(columns="path").copy()
    rows["model"] = model
    rows["prediction"] = probabilities.argmax(1)
    for idx in range(4):
        rows[f"p{idx}"] = probabilities[:, idx]
    return rows


def atomic_csv(frame, path):
    temporary = path.with_suffix(".tmp")
    frame.to_csv(temporary, index=False)
    temporary.replace(path)


def atomic_torch(value, path):
    temporary = path.with_suffix(".tmp")
    torch.save(value, temporary)
    temporary.replace(path)


def cached_features(path, net, frame, model, args, device, *, image_transform=None):
    if path.exists():
        features = torch.load(path, map_location="cpu", weights_only=True)
        if features.ndim != 2 or len(features) != len(frame):
            raise ValueError(f"Invalid feature cache: {path}")
        return features
    features = encode(net, frame, model, args, device, image_transform=image_transform)
    atomic_torch(features, path)
    return features


def limit_by_subtype(frame, count):
    if count is None:
        return frame
    if len(frame.groupby("label")) != 4 or (frame.groupby("label").size() < count).any():
        raise ValueError(f"Expected at least {count} images per subtype.")
    return frame.groupby("label", sort=False).head(count).reset_index(drop=True)


def input_hash(path):
    with Path(path).open("rb") as stream:
        digest = hashlib.sha256()
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def record_holdout_inputs(args, train, test):
    """Refuse to mix cached results with changed input bytes or sample membership."""
    frames = []
    for split, frame in (("Training", train), ("Testing", test)):
        identity = frame[["sample_id", "patient_id", "label"]].copy().assign(split=split)
        identity["image_sha256"] = frame.path.map(input_hash)
        frames.append(identity)
    path = args.output / f"{args.stage}_inputs.csv"
    identity = pd.concat(frames, ignore_index=True)
    if path.exists() and not identity.equals(pd.read_csv(path, keep_default_na=False)):
        raise ValueError("Hold-out inputs changed; choose a new run directory.")
    atomic_csv(identity, path)


def record_cv_inputs(frame, path):
    identity = frame.drop(columns="path")
    if path.exists() and not identity.equals(pd.read_csv(path, keep_default_na=False)):
        raise ValueError("CV assignments or inputs changed; choose a new run directory")
    atomic_csv(identity, path)


def run_cv(args, device):
    folds = getattr(args, "folds", None)
    models = ALL if folds else CV
    if folds:
        source, assignments = fixed_cv_inputs(args.manifest, folds, args.samples_per_class)
        source["image_sha256"] = source.path.map(input_hash)
        assignments["image_sha256"] = assignments.sample_id.map(
            source.set_index("sample_id").image_sha256)
        record_cv_inputs(source, args.output / "cv_training_slices.csv")
    else:
        source = all_data(args.workspace / "FTVTBreast" / "AllData", labels_from_xlsx(args.workspace))
        source = limit_by_subtype(source, args.samples_per_class)
        source["image_sha256"] = source.path.map(input_hash)
        assignments = cv_assignments(source, args.seed)
        source = assignments
    record_cv_inputs(assignments, args.output / "cv_patient_folds.csv")
    eval_indices = source.reset_index().set_index("sample_id").loc[assignments.sample_id, "index"].to_numpy()
    source_folds = source.fold.to_numpy()
    y = torch.tensor(source.label.to_numpy())
    target = args.output / "cv"
    target.mkdir(exist_ok=True)
    for model in args.models or models:
        if model not in models:
            raise ValueError(f"{model} is outside the selected CV protocol")
        out = target / model
        out.mkdir(exist_ok=True)
        if (out / "oof.csv").exists():
            continue
        features = None
        if model != "hybrid":
            seed_all(args.seed)
            print(f"CV {model}: encoding {len(source)} slices for {len(assignments)} patients", flush=True)
            net, _ = build(model, "custom", args.pretrained)
            features = cached_features(out / "features.pt", net, source, model, args, device)
            del net
            gc.collect()
            torch.cuda.empty_cache()
        result = []
        for fold in range(1, 6):
            progress = out / f"fold_{fold}"
            progress.mkdir(exist_ok=True)
            fold_predictions = progress / "predictions.csv"
            if fold_predictions.exists():
                result.append(pd.read_csv(fold_predictions, keep_default_na=False))
                continue
            seed = args.seed + fold
            seed_all(seed)
            validation = assignments.fold.eq(fold).to_numpy()
            test = eval_indices[validation]
            training = source_folds != fold
            if features is None:
                net, head = build(model, "custom", args.pretrained, holdout=True)
                training_data = Images(source.loc[training], model)
                validation_data = Images(source.iloc[test], model)
            else:
                net, head = None, make_head(features.shape[1])
                training_data = TensorDataset(features[training], y[training])
                validation_data = TensorDataset(features[test], y[test])
            probs, history = fit(net, head, training_data, validation_data, args, device,
                                 monitor_test=bool(folds), fold_seed=seed, progress=progress)
            frame = predictions(assignments.loc[validation], model, probs)
            result.append(frame)
            atomic_csv(history, out / f"fold_{fold}_history.csv")
            atomic_csv(frame, fold_predictions)
            del net, head
            if features is None:
                gc.collect()
                torch.cuda.empty_cache()
            print(f"CV {model} fold {fold}: {history.iloc[-1].test_accuracy:.4f}", flush=True)
        atomic_csv(pd.concat(result, ignore_index=True), out / "oof.csv")
        summarize_cv(args.output, assignments.drop(columns="path"), models)
    summarize_cv(args.output, assignments.drop(columns="path"), models)


def run_holdout(args, device):
    train, test = holdout(args.workspace / "FTVTBreast" / "BreastData", args.manifest)
    train = limit_by_subtype(train, args.samples_per_class)
    test = limit_by_subtype(test, args.samples_per_class)
    record_holdout_inputs(args, train, test)
    tasks = [(m, "custom") for m in (args.models or ALL)] if args.stage == "holdout" else [
        ("vit_l_16", variant) for variant in ("custom",) + ABLATIONS]
    rows = []
    for model, variant in tasks:
        out = args.output / args.stage / (model if args.stage == "holdout" else variant)
        out.mkdir(parents=True, exist_ok=True)
        if (out / "predictions.csv").exists():
            frame = pd.read_csv(out / "predictions.csv", keep_default_na=False)
            metrics = json.loads((out / "summary.json").read_text(encoding="utf8"))
        else:
            seed_all(args.seed)
            print(f"{args.stage}: {model} {variant}", flush=True)
            net, head = build(model, variant, args.pretrained, holdout=True)
            trainable = sum(p.numel() for mod in (net, head) for p in mod.parameters() if p.requires_grad)
            if any(p.requires_grad for p in net.parameters()):
                train_data, test_data = (Images(f, model) for f in (train, test))
                train_net = net
            else:
                x_train = cached_features(out / "train_features.pt", net, train, model, args, device)
                x_test = cached_features(out / "test_features.pt", net, test, model, args, device)
                train_data = TensorDataset(x_train, torch.tensor(train.label.to_numpy()))
                test_data = TensorDataset(x_test, torch.tensor(test.label.to_numpy()))
                net.cpu()
                train_net = None
            if variant in ("full", "last3"):
                checkpoint_vit_blocks(net)
            micro_batch = min(args.batch, args.full_micro_batch) if variant == "full" else args.batch
            lr = args.backbone_lr if variant in ("full", "last3") else args.lr
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            fit_args = argparse.Namespace(**vars(args))
            fit_args.lr = lr
            probs, history = fit(train_net, head, train_data, test_data, fit_args, device,
                                 args.monitor_test, micro_batch=micro_batch, progress=out)
            frame = predictions(test, model, probs)
            metrics, class_metrics, matrix = calculate(frame)
            metrics.update(model=model, variant=variant, trainable_parameters=trainable,
                           lr=lr, micro_batch=micro_batch, accumulation=args.batch // micro_batch)
            if device.type == "cuda":
                metrics["peak_allocated_gpu_mib"] = torch.cuda.max_memory_allocated(device) / 1024**2
            if args.manifest and args.samples_per_class is None:
                lo, hi = clustered_accuracy(frame, args.seed)
                metrics.update(accuracy_ci_low=lo, accuracy_ci_high=hi)
            atomic_csv(history, out / "history.csv")
            atomic_csv(class_metrics, out / "subtypes.csv")
            np.save(out / "confusion.npy", matrix)
            if args.checkpoints == "all" or (args.checkpoints == "occlusion" and
                    args.stage == "holdout" and model == "vit_l_16"):
                net.cpu()
                head.cpu()
                atomic_torch({"encoder": net.state_dict(), "head": head.state_dict(),
                            "model": model, "variant": variant, "pretrained": args.pretrained,
                            "amp": args.amp}, out / "model.pt")
            (out / "summary.json").write_text(json.dumps(metrics, indent=2), encoding="utf8")
            atomic_csv(frame, out / "predictions.csv")
            del net, head, train_net
            gc.collect()
            torch.cuda.empty_cache()
        rows.append(metrics)
    summary = pd.DataFrame(rows)
    if args.stage == "ablation":
        ref = summary.loc[summary.variant.eq("custom"), "accuracy"].item()
        summary["difference_pp"] = (summary.accuracy - ref) * 100
    else:
        holdout_dir = args.output / "holdout"
        all_summaries = [json.loads((holdout_dir / m / "summary.json").read_text(encoding="utf8"))
                         for m in ALL if (holdout_dir / m / "predictions.csv").exists()]
        summary = pd.DataFrame(all_summaries)
        for model in VITS:
            result = holdout_dir / model
            if not (result / "predictions.csv").exists():
                break
        else:
            epochs = []
            subtype = []
            for model in VITS:
                result = holdout_dir / model
                epochs.append(pd.read_csv(result / "history.csv").tail(1).assign(model=model))
                subtype.append(pd.read_csv(result / "subtypes.csv").assign(model=model))
            atomic_csv(pd.concat(epochs), args.output / "Table_04_final_epoch.csv")
            atomic_csv(summary[summary.model.isin(VITS)], args.output / "Table_05_ftvt_metrics.csv")
            atomic_csv(pd.concat(subtype), args.output / "Table_06_subtype_metrics.csv")
    atomic_csv(summary, args.output / ("Table_08_ablation.csv" if args.stage == "ablation"
                                      else "Table_07_holdout.csv"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["cv", "holdout", "ablation"])
    parser.add_argument("--workspace", type=Path, default=Path(__file__).resolve().parents[2])
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--manifest", type=Path)
    parser.add_argument("--folds", type=Path, help="Fixed patient fold CSV for manifest-based CV")
    parser.add_argument("--models", nargs="+", choices=ALL)
    parser.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--epochs", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--backbone-lr", type=float, default=1e-5)
    parser.add_argument("--full-micro-batch", type=int, default=4)
    parser.add_argument("--fp32", action="store_false", dest="amp")
    parser.add_argument("--checkpoints", choices=["all", "occlusion", "none"], default="occlusion")
    parser.add_argument("--checkpoint-interval", type=int, default=5,
                        help="Epochs between end-to-end checkpoints; heads are saved every epoch")
    parser.add_argument("--samples-per-class", type=int, help="Development subset, not for paper results")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--workers", type=int, default=0)
    parser.add_argument("--random-init", action="store_false", dest="pretrained")
    parser.add_argument("--monitor-test", action="store_true", help="Recreate historical per-epoch test curves")
    args = parser.parse_args()
    if args.epochs < 1 or args.batch < 2 or args.checkpoint_interval < 1 or min(args.lr, args.backbone_lr) <= 0:
        parser.error("Use a positive epoch count and learning rate and a batch size of at least two")
    if args.stage == "ablation" and (args.full_micro_batch < 2 or
            args.batch % min(args.full_micro_batch, args.batch)):
        parser.error("The full micro batch must be at least two and divide the effective batch.")
    if args.samples_per_class is not None and args.samples_per_class < (5 if args.stage == "cv" else 2):
        parser.error("The development subset is too small for this stage.")
    if args.stage == "ablation" and args.models:
        parser.error("The ablation stage always uses FTVT-L/16.")
    if args.folds and args.stage != "cv":
        parser.error("--folds applies only to CV.")
    if args.stage == "cv" and bool(args.folds) != bool(args.manifest):
        parser.error("For fixed CV, provide both --folds and --manifest.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment.")
    device = torch.device(args.device)
    torch.set_num_threads(min(8, os.cpu_count() or 1))
    args.output.mkdir(parents=True, exist_ok=True)
    cfg = dict(workspace=str(args.workspace.resolve()), device=str(device), batch=args.batch,
               epochs=args.epochs, lr=args.lr, seed=args.seed, pretrained=args.pretrained,
               monitor_test=args.monitor_test, torch=torch.__version__, torchvision=torchvision.__version__,
               backbone_lr=args.backbone_lr, full_micro_batch=args.full_micro_batch, amp=args.amp,
               checkpoints=args.checkpoints, samples_per_class=args.samples_per_class,
               checkpoint_interval=args.checkpoint_interval)
    if args.stage in ("holdout", "ablation"):
        cfg["manifest_sha256"] = hashlib.sha256(args.manifest.read_bytes()).hexdigest() if args.manifest else None
    if args.folds:
        cfg["folds_sha256"] = hashlib.sha256(args.folds.read_bytes()).hexdigest()
        cfg["manifest_sha256"] = hashlib.sha256(args.manifest.read_bytes()).hexdigest()
        cfg["cv_protocol"] = "fixed-training-patients"
        cfg["comparison_models"] = list(ALL)
    cfg_path = args.output / f"{args.stage}_config.json"
    if cfg_path.exists() and json.loads(cfg_path.read_text(encoding="utf8")) != cfg:
        raise ValueError("Run configuration changed; choose a new output directory")
    cfg_path.write_text(json.dumps(cfg, indent=2), encoding="utf8")
    if args.stage == "cv":
        run_cv(args, device)
    else:
        run_holdout(args, device)


if __name__ == "__main__":
    main()

