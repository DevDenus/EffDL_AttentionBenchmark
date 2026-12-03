"""Profile GDN forward at one shape: kernel launches and GPU kernel time per call, for each implementation.

python -m experiments.gdn_prep.profile_point --batch 1 --seq-len 4096 --heads 16 --head-dim 64

The sum of GPU kernel time is compared with the eager latency to see how much of a call is spent waiting for the
host to launch kernels. The preparation kernels (L2Norm, beta sigmoid, fused) are listed separately.
"""

import argparse
from collections import Counter

import torch
from torch.profiler import ProfilerActivity, profile

from layerbench.base import make_adapter

from .adapter import ADAPTER

IMPLS = ("fla", "fused_prep", "fused_strided")
PREP_KERNELS = ("l2norm", "sigmoid", "fused_qk")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--batch", type=int, default=1)
    parser.add_argument("--seq-len", type=int, default=4096)
    parser.add_argument("--heads", type=int, default=16)
    parser.add_argument("--head-dim", type=int, default=64)
    parser.add_argument("--iters", type=int, default=50)
    args = parser.parse_args()
    b, t, h, d = args.batch, args.seq_len, args.heads, args.head_dim
    params = {"batch_size": b, "seq_len": t, "heads": h, "head_dim": d, "d_model": h * d}
    device, dtype = torch.device("cuda"), torch.bfloat16
    adapters = {impl: make_adapter(ADAPTER, params, impl, device, dtype) for impl in IMPLS}
    for adapter in adapters.values():
        adapter.module.load_state_dict(adapters["fla"].module.state_dict())
        adapter.module.eval()
    x = torch.randn(b, t, h * d, device=device, dtype=dtype)

    print(f"B={b} T={t} H={h} D={d}, forward, {args.iters} calls")
    with torch.inference_mode():
        for name, adapter in adapters.items():
            for _ in range(30):
                adapter.forward(x)
            torch.cuda.synchronize()
            with profile(activities=[ProfilerActivity.CPU, ProfilerActivity.CUDA]) as prof:
                for _ in range(args.iters):
                    adapter.forward(x)
                torch.cuda.synchronize()
            kernels = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
            counts = Counter(e.name for e in kernels)
            prep = {k: c // args.iters for k, c in counts.items() if any(p in k for p in PREP_KERNELS)}
            gpu_us = sum(e.device_time for e in kernels) / args.iters
            prep_us = sum(e.device_time for e in kernels if e.name in prep) / args.iters
            print(f"  {name:13s} kernels/call={len(kernels) / args.iters:5.1f}  GPU kernel time/call={gpu_us:7.1f} us  "
                  f"preparation: {prep}, {prep_us:5.1f} us")


if __name__ == "__main__":
    main()
