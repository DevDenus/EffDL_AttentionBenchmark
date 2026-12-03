"""Peak allocations of stock and fused GDN per shape and mode, and the tensors alive at the peak.

python -m experiments.gdn_prep.memory_profile --out results/gdn_prep/rtx4090/memory.json [--explain]

For every shape, mode (forward without cache, prefill with cache, train = forward + backward) and implementation:
  peak_delta   - max_memory_allocated during one call minus memory allocated before it
  retained     - train only: memory still allocated after the forward, i.e. activations saved for backward
With --explain, the caching-allocator trace of one call (B=1, T=4096, 16x64) is replayed and the allocations alive
at the peak are listed with the source line that made them.
"""

import argparse
import json
from pathlib import Path

import torch

from layerbench.base import make_adapter

from .adapter import ADAPTER

SHAPES = [(1, 4096, 16, 64), (1, 16384, 16, 64), (4, 8192, 16, 64), (1, 16384, 16, 128), (1, 16384, 4, 32)]
IMPLS = ("fla", "fused_prep", "fused_strided")
MiB = 2**20


def build(shape, dtype=torch.bfloat16):
    b, t, h, d = shape
    params = {"batch_size": b, "seq_len": t, "heads": h, "head_dim": d, "d_model": h * d}
    adapters = {impl: make_adapter(ADAPTER, params, impl, "cuda", dtype) for impl in IMPLS}
    for adapter in adapters.values():
        adapter.module.load_state_dict(adapters["fla"].module.state_dict())
    return adapters, torch.randn(b, t, h * d, device="cuda", dtype=dtype)


def call(adapter, mode, x):
    if mode == "train":
        adapter.module.train()
        inp = x.detach().requires_grad_()
        y = adapter.forward(inp)
        retained = torch.cuda.memory_allocated()
        torch.autograd.grad(y, (inp, *adapter.module.parameters()), torch.ones_like(y))
        return retained
    adapter.module.eval()
    with torch.inference_mode():
        out = adapter.forward(x) if mode == "forward" else adapter.prefill(x)
        del out
    return None


def measure(adapter, mode, x):
    for _ in range(2):
        call(adapter, mode, x)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    torch.cuda.reset_peak_memory_stats()
    before = torch.cuda.memory_allocated()
    retained = call(adapter, mode, x)
    torch.cuda.synchronize()
    row = {"peak_delta_mib": (torch.cuda.max_memory_allocated() - before) / MiB}
    if retained is not None:
        row["retained_mib"] = (retained - before) / MiB
    return row


def source(frames):
    for frame in frames:
        name = frame["filename"]
        if name.endswith(".py") and "/torch/" not in name and "/triton/" not in name:
            short = name.split("site-packages/")[-1].split("EffDL_AttentionBenchmark/")[-1]
            return f"{short}:{frame['line']} {frame['name']}"
    return "?"


def explain(adapter, mode, x):
    for _ in range(2):
        call(adapter, mode, x)
    torch.cuda.synchronize()
    torch.cuda.memory._record_memory_history(max_entries=200000, stacks="python")
    call(adapter, mode, x)
    torch.cuda.synchronize()
    snapshot = torch.cuda.memory._snapshot()
    torch.cuda.memory._record_memory_history(enabled=None)
    live, current, peak, at_peak = {}, 0, 0, {}
    for event in snapshot["device_traces"][0]:
        if event["action"] == "alloc":
            live[event["addr"]] = event
            current += event["size"]
            if current > peak:
                peak, at_peak = current, dict(live)
        elif event["action"] == "free_completed" and event["addr"] in live:
            current -= live.pop(event["addr"])["size"]
    blocks = [{"mib": e["size"] / MiB, "source": source(e.get("frames", []))}
              for e in sorted(at_peak.values(), key=lambda e: -e["size"]) if e["size"] >= MiB / 4]
    return {"peak_of_call_mib": peak / MiB, "alive_at_peak": blocks}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--explain", action="store_true")
    args = parser.parse_args()
    torch.manual_seed(0)
    rows = []
    for shape in SHAPES:
        adapters, x = build(shape)
        q_mib = shape[0] * shape[1] * shape[2] * shape[3] * 2 / MiB
        for mode in ("forward", "prefill", "train"):
            row = {"shape": list(shape), "mode": mode, "q_tensor_mib": q_mib,
                   **{impl: measure(adapter, mode, x) for impl, adapter in adapters.items()}}
            rows.append(row)
            cells = " | ".join(f"{impl} {row[impl]['peak_delta_mib']:.1f}"
                               + (f" (retained {row[impl]['retained_mib']:.1f})" if "retained_mib" in row[impl] else "")
                               for impl in IMPLS)
            print(f"{shape} {mode:7s} Q={q_mib:.1f} MiB | peak delta MiB: {cells}", flush=True)
        del adapters, x
        torch.cuda.empty_cache()
    result = {"points": rows}
    if args.explain:
        adapters, x = build((1, 4096, 16, 64))
        result["explain"] = {f"{impl}/{mode}": explain(adapters[impl], mode, x)
                             for impl in IMPLS for mode in ("forward", "prefill", "train")}
        for key, value in result["explain"].items():
            print(f"== {key}: peak {value['peak_of_call_mib']:.1f} MiB")
            for block in value["alive_at_peak"]:
                print(f"   {block['mib']:7.2f} MiB  {block['source']}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
