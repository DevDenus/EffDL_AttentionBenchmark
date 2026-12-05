"""Summarize paired_speed JSONL runs: per-pair speedup with a bootstrap confidence interval.

python -m experiments.gdn_prep.analyze_paired run1.jsonl [run2.jsonl ...] [--impl fused_strided] [--markdown out.md]

For every point and mode, sample i of every implementation comes from the same rotation, so the statistic is the
median of per-sample differences (fla - impl) and of per-sample ratios fla / impl. A gain is reported as
significant only when the 95% bootstrap interval of the median difference excludes zero in every run.
"""

import argparse
import json
from pathlib import Path

import numpy as np


MODES = ("prep", "forward", "train", "prefill")


def load(path):
    meta, points = None, {}
    for line in Path(path).read_text().splitlines():
        row = json.loads(line)
        if row["kind"] == "meta":
            meta = row
        elif row["status"] == "ok":
            p = row["params"]
            key = (p["heads"], p["head_dim"], p["batch_size"], p["seq_len"], row["mode"])
            points[key] = {impl: {"samples": np.asarray(v["samples_ms"]), "mem": v["peak_allocated_delta_bytes"]}
                           for impl, v in row["implementations"].items()}
    return meta, points


def summarize(native, fused, rng, boot=10000):
    diff = native - fused
    idx = rng.integers(0, len(diff), size=(boot, len(diff)))
    lo, hi = np.quantile(np.median(diff[idx], axis=1), [0.025, 0.975])
    return {
        "native_p50": float(np.median(native)),
        "fused_p50": float(np.median(fused)),
        "diff_p50_us": float(np.median(diff)) * 1e3,
        "diff_ci_us": (lo * 1e3, hi * 1e3),
        "ratio_p50": float(np.median(native / fused)),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", nargs="+", type=Path)
    parser.add_argument("--markdown", type=Path, help="also write the table to this file")
    parser.add_argument("--impl", default="fused_prep", help="implementation compared against the stock fla")
    args = parser.parse_args()
    rng = np.random.default_rng(0)
    runs = [load(path) for path in args.runs]
    keys = sorted(set.intersection(*(set(points) for _, points in runs)),
                  key=lambda k: (k[1] != 64, k[0], k[2], k[3], MODES.index(k[4])))

    lines = [
        f"GPU: {runs[0][0]['gpu']}, torch {runs[0][0]['torch']}, {runs[0][0]['dtype']}, "
        f"{runs[0][0]['samples']} pairs per point, {len(runs)} independent runs, "
        f"{'CUDA graph replay' if runs[0][0].get('graph') else 'eager'}. Compared: {args.impl} vs fla.",
        "",
        "Speedup = median of per-pair fla/impl. Δ = median per-pair (fla − impl), µs, with 95% bootstrap CI. "
        "✓ = CI excludes zero in every run.",
        "",
        "| H×D | B | T | mode | fla p50, ms | impl p50, ms | speedup | Δ, µs [95% CI] per run | peak Δ alloc fla / impl, MiB | |",
        "|---|---:|---:|---|---:|---:|---:|---|---:|---|",
    ]
    for key in keys:
        heads, dim, batch, length, mode = key
        stats = [summarize(points[key]["fla"]["samples"], points[key][args.impl]["samples"], rng) for _, points in runs]
        native = np.median([s["native_p50"] for s in stats])
        fused = np.median([s["fused_p50"] for s in stats])
        ratio = np.median([s["ratio_p50"] for s in stats])
        cis = "; ".join(f"{s['diff_p50_us']:+.1f} [{s['diff_ci_us'][0]:+.1f}, {s['diff_ci_us'][1]:+.1f}]" for s in stats)
        positive = all(s["diff_ci_us"][0] > 0 for s in stats)
        negative = all(s["diff_ci_us"][1] < 0 for s in stats)
        mark = "✓" if positive else ("✗ slower" if negative else "")
        mem_native, mem_fused = (runs[0][1][key][impl]["mem"] / 2**20 for impl in ("fla", args.impl))
        lines.append(f"| {heads}×{dim} | {batch} | {length} | {mode} | {native:.3f} | {fused:.3f} | {ratio:.3f}× | "
                     f"{cis} | {mem_native:.1f} / {mem_fused:.1f} | {mark} |")
    text = "\n".join(lines)
    print(text)
    if args.markdown:
        args.markdown.write_text(text + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
