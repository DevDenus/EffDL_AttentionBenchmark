"""Alternate native and fused GDN on the same CUDA inputs and keep the raw event times."""

import argparse
import itertools
import json
from pathlib import Path

import torch

from bench_layers import combos, load, point_params
from common import cap_vram
from layerbench.base import make_adapter

from .adapter import ADAPTER


def callbacks(params, mode, dtype, device):
    b, t, h, d = (params[key] for key in ("batch_size", "seq_len", "heads", "head_dim"))
    if mode == "prep":
        from fla.modules.norm.l2norm import l2norm_fwd
        from fla.ops.common.gate import fused_beta_sigmoid_fwd

        from .kernel import fused_qk_beta

        q = torch.randn((b, t, h, d), device=device, dtype=dtype)
        k = torch.randn_like(q)
        beta = torch.randn((b, t, h), device=device, dtype=dtype)

        def native():
            return l2norm_fwd(q), l2norm_fwd(k), fused_beta_sigmoid_fwd(beta)

        return native, lambda: fused_qk_beta(q, k, beta)

    native = make_adapter(ADAPTER, params, "fla", device, dtype)
    fused = make_adapter(ADAPTER, params, "fused_prep", device, dtype)
    fused.module.load_state_dict(native.module.state_dict(), strict=True)
    x = torch.randn((b, t, h * d), device=device, dtype=dtype)
    if mode == "train":
        x.requires_grad_()
        incoming = torch.randn_like(x)

        def train(adapter, inputs):
            return torch.autograd.grad(adapter.forward(x), inputs, incoming)

        native_inputs = (x, *native.module.parameters())
        fused_inputs = (x, *fused.module.parameters())
        return lambda: train(native, native_inputs), lambda: train(fused, fused_inputs)
    native.module.eval()
    fused.module.eval()
    if mode == "prefill":
        return lambda: native.prefill(x), lambda: fused.prefill(x)
    return lambda: native.forward(x), lambda: fused.forward(x)


def measure(operations, warmup, samples):
    for pair in range(warmup):
        order = (0, 1) if pair % 2 == 0 else (1, 0)
        for i in order:
            operations[i]()
    torch.cuda.synchronize()
    pairs = [[(torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True))
              for _ in operations] for _ in range(samples)]
    for pair, events in enumerate(pairs):
        order = (0, 1) if pair % 2 == 0 else (1, 0)
        for i in order:
            start, end = events[i]
            start.record()
            result = operations[i]()
            end.record()
            del result
    torch.cuda.synchronize()

    deltas = []
    for operation in operations:
        torch.cuda.reset_peak_memory_stats()
        before = torch.cuda.memory_allocated()
        result = operation()
        torch.cuda.synchronize()
        deltas.append(torch.cuda.max_memory_allocated() - before)
        del result

    result = {}
    for i, label in enumerate(("fla", "fused_prep")):
        times = [events[i][0].elapsed_time(events[i][1]) for events in pairs]
        quantiles = torch.tensor(times, dtype=torch.float64).quantile(torch.tensor([0.5, 0.95], dtype=torch.float64))
        result[label] = {
            "samples_ms": times,
            "p50_ms": quantiles[0].item(),
            "p95_ms": quantiles[1].item(),
            "peak_allocated_delta_bytes": deltas[i],
        }
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("experiments/gdn_prep/bench.yaml"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--modes", nargs="+", choices=("prep", "forward", "train", "prefill"),
                        default=("prep", "forward", "train", "prefill"))
    parser.add_argument("--samples", type=int, default=100)
    parser.add_argument("--warmup", type=int, default=20)
    args = parser.parse_args()
    if args.samples < 20 or args.warmup < 1:
        parser.error("use at least 20 samples and one warmup pair")
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for paired timings")
    cfg = load(args.config.resolve(), [])
    device = torch.device("cuda")
    dtype = getattr(torch, cfg["dtype"])
    vram_cap = cap_vram(torch, cfg["vram_headroom_gb"])
    torch.backends.cuda.matmul.allow_tf32 = True  # Matches the stock layer benchmark.
    torch.manual_seed(cfg["seed"])
    combo = combos(cfg)[0]
    points = {}
    for sweep in combo["sweeps"].values():
        for value in sweep["values"]:
            params = point_params(cfg, combo, sweep, value)
            points[json.dumps(params, sort_keys=True)] = params
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("x", encoding="utf-8") as file:
        meta = {"kind": "meta", "gpu": torch.cuda.get_device_name(device), "torch": torch.__version__,
                "dtype": cfg["dtype"], "seed": cfg["seed"], "warmup_pairs": args.warmup, "samples": args.samples,
                "vram_cap_bytes": vram_cap}
        file.write(json.dumps(meta) + "\n")
        for params, mode in itertools.product(points.values(), args.modes):
            row = {"kind": "point", "params": params, "mode": mode}
            try:
                context = torch.enable_grad if mode == "train" else torch.inference_mode
                with context():
                    operations = callbacks(params, mode, dtype, device)
                    row.update(status="ok", implementations=measure(operations, args.warmup, args.samples))
            except torch.cuda.OutOfMemoryError:
                row["status"] = "oom"
            finally:
                operations = None
            file.write(json.dumps(row) + "\n")
            file.flush()
            print(f"B={params['batch_size']} T={params['seq_len']} {mode}: {row['status']}", flush=True)


if __name__ == "__main__":
    main()
