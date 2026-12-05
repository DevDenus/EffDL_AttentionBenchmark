"""Sweep launch parameters of the strided Q/K/beta kernel against the stock FLA preparation.

Note: on the WSL2 RTX 4090 these profiler timings drift by up to 2x between runs (GPU clocks are not locked), which
is enough to compare the stock preparation with the strided kernel (2x fewer bytes) but not to rank launch
configurations. The configurations are ranked with tune_prep_ncu.py instead. The committed tune_prep*.json come from an
earlier version that also swept an evict_first cache hint on the Q/K loads (keys ending in "e"); it had no stable
effect and was removed from the kernel.

python -m experiments.gdn_prep.tune_prep --out results/gdn_prep/rtx4090/tune_prep.json

Inputs mimic the layer: Q and K are packed slices of one [B, T, 3 * H * D] buffer (FLA's fused short-convolution
output), beta is contiguous [B, T, H]. Each variant is timed as pure GPU kernel time from torch.profiler (launch
overhead excluded), with L2 flushed before every iteration so inputs come from DRAM, as after the convolution.

Variants:
  stock      - what FLA runs: contiguous copies of Q and K, l2norm_fwd x2, fused_beta_sigmoid_fwd
  fused_prep - the original experiment: contiguous copies of Q and K, fused_qk_beta (16 rows x 4 warps)
  strided    - fused_qk_beta_strided reading the slices in place, for every block_rows x num_warps
"""

import argparse
import itertools
import json
import sys
import time
from pathlib import Path
from statistics import median

import torch
from torch.profiler import ProfilerActivity, profile

from . import kernel

SHAPES = [(1, 4096, 16, 64), (1, 16384, 16, 64), (4, 8192, 16, 64), (8, 16384, 16, 64), (4, 8192, 32, 128),
          (1, 16384, 4, 32), (8, 16384, 4, 32)]
BLOCK_ROWS = (1, 2, 4, 8, 16, 32, 64)
NUM_WARPS = (1, 2, 4, 8)
PEAK_BYTES_PER_S = 1008e9  # RTX 4090: 384-bit GDDR6X at 21 Gbps


def gpu_time_us(fn, flush, iters, rounds=3):
    """Median over rounds of the mean per-iteration GPU kernel time of fn, excluding the L2 flush kernel."""
    for _ in range(3):
        flush.zero_()
        fn()
    torch.cuda.synchronize()
    results = []
    for _ in range(rounds):
        with profile(activities=[ProfilerActivity.CUDA]) as prof:
            for _ in range(iters):
                flush.zero_()
                fn()
            torch.cuda.synchronize()
        kernels = [e for e in prof.events() if e.device_type == torch.autograd.DeviceType.CUDA]
        flush_names = {"FillFunctor", "fill_kernel"}
        total = sum(e.device_time for e in kernels if not any(n in e.name for n in flush_names))
        results.append(total / iters)
    return median(results)


def algorithmic_bytes(b, t, h, d, elem=2):
    n = b * t * h
    return 2 * n * d * elem * 2 + n * elem + 3 * n * 4  # read+write Q/K, read beta, write beta and two rstd (FP32)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--iters", type=int, default=30)
    parser.add_argument("--shapes", nargs="+", type=int, help="indices into SHAPES (default: all)")
    parser.add_argument("--verbose", action="store_true", help="print the time of every configuration")
    args = parser.parse_args()
    from fla.modules.norm.l2norm import l2norm_fwd
    from fla.ops.common.gate import fused_beta_sigmoid_fwd

    dev, dtype = torch.device("cuda"), torch.bfloat16
    flush = torch.empty(256 * 2**20 // 4, dtype=torch.int32, device=dev)
    rows = []
    torch.manual_seed(0)
    with torch.inference_mode():
        for b, t, h, d in [SHAPES[i] for i in (args.shapes or range(len(SHAPES)))]:
            buf = torch.randn(b, t, 3, h * d, device=dev, dtype=dtype)
            q, k = (buf[:, :, i].unflatten(-1, (h, d)) for i in (0, 1))
            beta = torch.randn(b, t, h, device=dev, dtype=dtype)
            variants = {
                "stock": lambda: (l2norm_fwd(q.contiguous()), l2norm_fwd(k.contiguous()), fused_beta_sigmoid_fwd(beta)),
                "fused_prep": lambda: kernel.fused_qk_beta(q.contiguous(), k.contiguous(), beta),
            }
            timings = {}
            for name, fn in variants.items():
                started = time.time()
                timings[name] = gpu_time_us(fn, flush, args.iters)
                if args.verbose:
                    print(f"  {name}: {timings[name]:.1f} us ({time.time() - started:.1f} s wall)", file=sys.stderr, flush=True)
            strided = {}
            for block_rows, warps in itertools.product(BLOCK_ROWS, NUM_WARPS):
                if block_rows * triton_block(d) < 32 * warps:  # fewer elements than threads
                    continue
                kernel.STRIDED_CONFIG.update(block_rows=block_rows, num_warps=warps)
                started = time.time()
                strided[(block_rows, warps)] = gpu_time_us(
                    lambda: kernel.fused_qk_beta_strided(q, k, beta), flush, args.iters)
                if args.verbose:
                    print(f"  {block_rows}x{warps}: {strided[(block_rows, warps)]:.1f} us "
                          f"({time.time() - started:.1f} s wall)", file=sys.stderr, flush=True)
            default = strided[(min(16, 8192 // triton_block(d)), 4)]
            best_cfg = min(strided, key=strided.get)
            nbytes = algorithmic_bytes(b, t, h, d)
            row = {"shape": [b, t, h, d], "stock_us": timings["stock"], "fused_prep_us": timings["fused_prep"],
                   "strided_default_us": default, "strided_best_us": strided[best_cfg],
                   "best_config": {"block_rows": best_cfg[0], "num_warps": best_cfg[1]},
                   "strided_default_bw_pct": 100 * nbytes / (default * 1e-6) / PEAK_BYTES_PER_S,
                   "all_strided_us": {f"{r}x{w}": v for (r, w), v in strided.items()}}
            rows.append(row)
            print(f"B={b} T={t} H={h} D={d}: stock {timings['stock']:.1f} us, fused_prep {timings['fused_prep']:.1f}, "
                  f"strided default {default:.1f} ({row['strided_default_bw_pct']:.0f}% of peak DRAM), "
                  f"best {strided[best_cfg]:.1f} at {best_cfg}", flush=True)
            del buf, q, k, beta
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(rows, indent=1))
    kernel.STRIDED_CONFIG.update(block_rows=None, num_warps=None)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(rows, indent=1))


def triton_block(d):
    return 1 << (d - 1).bit_length()


if __name__ == "__main__":
    main()
