"""Tune launch parameters of the strided Q/K/beta kernel with Nsight Compute (locked clocks, flushed caches).

python -m experiments.gdn_prep.tune_prep_ncu --out results/gdn_prep/rtx4090/v2/tune_prep_ncu.json

The profiler-based sweep in tune_prep.py is not reproducible at the few-percent level on this machine (GPU clocks
drift between bursts). Here ncu locks clocks to base and flushes all caches before every kernel, so each launch
configuration of the same kernel is timed under identical conditions. ncu is only used to rank configurations of
this one kernel: isolated kernels with flushed caches do not reflect L2 reuse between consecutive kernels, so the
comparison with the stock preparation is done at layer level (paired_speed).
"""

import argparse
import csv
import io
import itertools
import json
import os
import subprocess
import sys
from pathlib import Path
from statistics import median

SHAPES = [(1, 4096, 16, 64), (1, 16384, 16, 64), (4, 8192, 16, 64), (8, 16384, 16, 64),
          (1, 16384, 16, 128), (4, 8192, 32, 128),
          (1, 16384, 4, 32), (8, 16384, 4, 32), (4, 8192, 16, 32)]
BLOCK_ROWS = (1, 2, 4, 8, 16, 32, 64)
NUM_WARPS = (1, 2, 4, 8)
REPEATS = 3
NCU = os.environ.get("NCU", "/usr/local/cuda-13.0/bin/ncu")


def configs(d):
    block_d = 1 << (d - 1).bit_length()
    return [(r, w) for r, w in itertools.product(BLOCK_ROWS, NUM_WARPS) if r * block_d >= 32 * w]


def child():
    """Workload run under ncu: every shape x config, REPEATS launches each, in a fixed order."""
    import torch

    from . import kernel

    torch.manual_seed(0)
    with torch.inference_mode():
        for b, t, h, d in SHAPES:
            buf = torch.randn(b, t, 3, h * d, device="cuda", dtype=torch.bfloat16)
            q, k = (buf[:, :, i].unflatten(-1, (h, d)) for i in (0, 1))
            beta = torch.randn(b, t, h, device="cuda", dtype=torch.bfloat16)
            for rows, warps in configs(d):
                kernel.STRIDED_CONFIG.update(block_rows=rows, num_warps=warps)
                for _ in range(REPEATS):
                    kernel.fused_qk_beta_strided(q, k, beta)
            torch.cuda.synchronize()
            del buf, q, k, beta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--child", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    if args.child:
        child()
        return
    cmd = [NCU, "--csv", "--clock-control", "base", "--cache-control", "all", "--kernel-name", "fused_qk_beta_strided_kernel",
           "--metrics", "gpu__time_duration.sum,dram__throughput.avg.pct_of_peak_sustained_elapsed",
           sys.executable, "-m", "experiments.gdn_prep.tune_prep_ncu", "--child"]
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True)
    lines = [line for line in proc.stdout.splitlines() if line.startswith('"')]
    records = list(csv.DictReader(io.StringIO("\n".join(lines))))
    launches = {}
    for rec in records:
        launches.setdefault(int(rec["ID"]), {})[rec["Metric Name"]] = float(rec["Metric Value"].replace(",", ""))
    ordered = [launches[i] for i in sorted(launches)]
    expected = sum(len(configs(d)) * REPEATS for *_, d in SHAPES)
    if len(ordered) != expected:
        raise SystemExit(f"expected {expected} profiled launches, got {len(ordered)}")
    rows, cursor = [], 0
    for b, t, h, d in SHAPES:
        timings = {}
        for cfg in configs(d):
            reps = ordered[cursor:cursor + REPEATS]
            cursor += REPEATS
            timings[f"{cfg[0]}x{cfg[1]}"] = {
                "us": median(r["gpu__time_duration.sum"] for r in reps) / 1e3,  # ncu reports ns
                "dram_pct": median(r["dram__throughput.avg.pct_of_peak_sustained_elapsed"] for r in reps),
                "spread_pct": 100 * (max(r["gpu__time_duration.sum"] for r in reps)
                                     / min(r["gpu__time_duration.sum"] for r in reps) - 1),
            }
        best = min(timings, key=lambda c: timings[c]["us"])
        default = f"{min(16, 8192 // (1 << (d - 1).bit_length()))}x4"
        rows.append({"shape": [b, t, h, d], "best": best, "default": default, "configs": timings})
        print(f"B={b} T={t} H={h} D={d}: default {default} {timings[default]['us']:.1f} us "
              f"({timings[default]['dram_pct']:.0f}% DRAM), best {best} {timings[best]['us']:.1f} us "
              f"({timings[best]['dram_pct']:.0f}% DRAM), max repeat spread "
              f"{max(v['spread_pct'] for v in timings.values()):.1f}%", flush=True)

    choice = {}
    for d in sorted({s[3] for s in SHAPES}):
        group = [r for r in rows if r["shape"][3] == d]
        regret = {c: max(r["configs"][c]["us"] / r["configs"][r["best"]]["us"] for r in group) for c in group[0]["configs"]}
        pick = min(regret, key=regret.get)
        choice[d] = {"config": pick, "worst_regret": regret[pick], "default_worst_regret": regret[group[0]["default"]]}
        print(f"D={d}: pick {pick} (worst slowdown vs per-shape best {100 * (regret[pick] - 1):.1f}%), "
              f"default {group[0]['default']} worst slowdown {100 * (regret[group[0]['default']] - 1):.1f}%")
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"clock_control": "base", "cache_control": "all", "repeats": REPEATS,
                                        "shapes": rows, "choice": choice}, indent=1))


if __name__ == "__main__":
    main()
