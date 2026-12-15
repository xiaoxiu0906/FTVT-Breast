"""Count model parameters/MACs and benchmark timed forwards on CPU or CUDA."""
import argparse
import json
import platform
from pathlib import Path
from time import perf_counter

from fvcore.nn import FlopCountAnalysis
from fvcore.nn.jit_handles import get_shape
import pandas as pd
import torch
from torch import nn

from models import ALL, build


def sdpa(inputs, outputs):
    q, k, v = map(get_shape, inputs[:3])
    return int(torch.tensor(q[:-2]).prod().item() * q[-2] * k[-2] * (q[-1] + v[-1]))


def count_macs(model, filename):
    with torch.no_grad():
        analysis = FlopCountAnalysis(model, torch.zeros(1, 3, 224, 224))
        analysis.set_op_handle("aten::scaled_dot_product_attention", sdpa)
        analysis.unsupported_ops_warnings(False).uncalled_modules_warnings(False)
        operators = analysis.by_operator()
    counted = ("conv", "linear", "matmul", "bmm", "einsum", "addmm", "scaled_dot_product_attention")
    filename.write_text(json.dumps({"operators": dict(operators),
        "unsupported": dict(analysis.unsupported_ops()), "mac_operators": counted}, indent=2),
        encoding="utf8")
    return sum(operators.get(op, 0) for op in counted)


@torch.inference_mode()
def time_forward(model, inputs, warmup, repeats, amp):
    device = inputs.device
    with torch.autocast(device_type=device.type, enabled=amp and device.type == "cuda"):
        for _ in range(warmup):
            model(inputs)
        if device.type == "cuda":
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            start, stop = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            start.record()
            for _ in range(repeats):
                model(inputs)
            stop.record()
            stop.synchronize()
            duration = start.elapsed_time(stop) / 1000 / repeats
            peak = torch.cuda.max_memory_allocated(device) / 1024**2
        else:
            start = perf_counter()
            for _ in range(repeats):
                model(inputs)
            duration = (perf_counter() - start) / repeats
            peak = None
    return duration, peak


def profile(names, output, threads, warmup, repeats, devices, batches, amp):
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(threads)
    current_fastpath = torch.backends.mha.get_fastpath_enabled()
    rows = []
    try:
        for name in names:
            net, head = build(name, "custom", False)
            model = nn.Sequential(net, head).eval()
            params = sum(p.numel() for p in model.parameters())
            torch.backends.mha.set_fastpath_enabled(False)
            macs = count_macs(model, output / f"{name}_operators.json")
            torch.backends.mha.set_fastpath_enabled(current_fastpath)
            for backend in devices:
                device = torch.device(backend)
                model.to(device)
                for batch in batches:
                    inputs = torch.zeros(batch, 3, 224, 224, device=device)
                    duration, peak = time_forward(model, inputs, warmup, repeats, amp)
                    rows.append(dict(model=name, device=backend, parameters=params, macs_per_image=macs,
                        batch=batch, warmup=warmup, repeats=repeats,
                        precision="amp_fp16" if amp and backend == "cuda" else "fp32",
                        milliseconds_per_batch=1000 * duration, milliseconds_per_image=1000 * duration / batch,
                        images_per_second=batch / duration, peak_allocated_gpu_mib=peak,
                        timing="CUDA events" if backend == "cuda" else "wall clock",
                        hardware=torch.cuda.get_device_name(device) if backend == "cuda" else platform.processor(),
                        cpu_threads=threads, torch=torch.__version__))
                    del inputs
                model.cpu()
            print(f"{name}: {macs / 1e9:.3f} GMAC/image", flush=True)
    finally:
        torch.backends.mha.set_fastpath_enabled(current_fastpath)
    frame = pd.DataFrame(rows)
    for backend in devices:
        frame[frame.device.eq(backend)].to_csv(output / f"Table_11_{backend}_benchmark.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", choices=ALL, nargs="+", default=ALL)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--devices", choices=["cpu", "cuda"], nargs="+", default=["cuda", "cpu"])
    parser.add_argument("--batches", type=int, nargs="+", default=[1, 16])
    parser.add_argument("--threads", type=int, default=16)
    parser.add_argument("--warmup", type=int, default=10)
    parser.add_argument("--repeats", type=int, default=100)
    parser.add_argument("--amp", action="store_true", help="Use FP16 autocast for the CUDA benchmark")
    args = parser.parse_args()
    if min([args.threads, args.repeats] + args.batches) < 1 or args.warmup < 0:
        parser.error("Threads, repeats and batches must be positive; warmups cannot be negative.")
    if "cuda" in args.devices and not torch.cuda.is_available():
        parser.error("CUDA is unavailable in this Python environment.")
    profile(args.models, args.output, args.threads, args.warmup, args.repeats,
            args.devices, args.batches, args.amp)

