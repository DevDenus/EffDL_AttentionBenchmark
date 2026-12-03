"""Export round-2 results as JSON files {rows, meta} for the comparison dashboard.

python -m experiments.gdn_prep.export_dashboard --out results/gdn_prep/rtx4090/v2/dashboard

speed.json    one row per regime x point: speedup vs fla of fused_prep (fp_*) and fused_strided (fs_*) per mode,
              with the verdict of the paired bootstrap test (faster / slower / n.s. over both runs)
latency.json  one row per regime x point x mode x impl: mean / p50 / p95 / p99 over both runs, time saved vs fla
details.json  one row per regime x point x mode x impl: p50 times and the 95% CI of the per-pair difference per run
overhead.json stock fla, eager vs CUDA graph p50 per point and mode, and the share of eager time spent waiting on CPU
memory.json   peak allocation delta per shape, mode and implementation
tuning.json   worst slowdown of launch configurations vs the per-shape best, three ncu runs
quality.json  answers and logits of fused vs stock on the trained synthetic models
"""

import argparse
import json
from pathlib import Path
from statistics import median

import numpy as np

from .analyze_paired import MODES, load, summarize

ROOT = Path("results/gdn_prep/rtx4090")
V2 = ROOT / "v2"
IMPLS = {"fused_prep": "fp", "fused_strided": "fs"}


def point_label(heads, dim, batch, length):
    return f"{heads}×{dim} · B={batch} · T={length // 1024}K"


def point_slug(heads, dim, batch, length):
    return f"{heads}x{dim}-b{batch}-t{length // 1024}k"


def verdict(stats):
    if all(s["diff_ci_us"][0] > 0 for s in stats):
        return "faster"
    if all(s["diff_ci_us"][1] < 0 for s in stats):
        return "slower"
    return "n.s."


def speed_rows():
    wide, long, overhead = [], [], []
    rng = np.random.default_rng(0)
    eager_points = {}
    for regime in ("graph", "eager"):
        runs = [load(V2 / f"paired_{regime}_run{i}.jsonl") for i in (1, 2)]
        keys = sorted(set.intersection(*(set(points) for _, points in runs)),
                      key=lambda k: (k[1] != 64, k[0], k[2], k[3], MODES.index(k[4])))
        by_point = {}
        for key in keys:
            heads, dim, batch, length, mode = key
            point, slug = point_label(heads, dim, batch, length), point_slug(heads, dim, batch, length)
            row = by_point.setdefault(point, {
                "key": f"{regime}-{slug}", "regime": regime, "point": point, "shape": f"{heads}×{dim}",
                "batch": batch, "seq_len": length})
            fla_p50 = median(float(np.median(points[key]["fla"]["samples"])) for _, points in runs)
            if mode != "prep":
                eager_points.setdefault((point, slug, mode), {})[regime] = fla_p50
            for impl, prefix in IMPLS.items():
                stats = [summarize(points[key]["fla"]["samples"], points[key][impl]["samples"], rng)
                         for _, points in runs]
                speedup = round(float(median(s["ratio_p50"] for s in stats)), 4)
                row[f"{prefix}_{mode}"] = speedup
                row[f"{prefix}_{mode}_verdict"] = verdict(stats)
                long.append({
                    "key": f"{regime}-{slug}-{mode}-{impl}", "regime": regime, "point": point, "mode": mode,
                    "impl": impl, "fla_p50_ms": round(fla_p50, 4),
                    "impl_p50_ms": round(median(s["fused_p50"] for s in stats), 4), "speedup": speedup,
                    "verdict": verdict(stats),
                    "run1_delta_us": round(stats[0]["diff_p50_us"], 1),
                    "run1_ci_lo_us": round(stats[0]["diff_ci_us"][0], 1),
                    "run1_ci_hi_us": round(stats[0]["diff_ci_us"][1], 1),
                    "run2_delta_us": round(stats[1]["diff_p50_us"], 1),
                    "run2_ci_lo_us": round(stats[1]["diff_ci_us"][0], 1),
                    "run2_ci_hi_us": round(stats[1]["diff_ci_us"][1], 1),
                })
        wide.extend(by_point.values())
    for (point, slug, mode), times in eager_points.items():
        if mode == "prefill":
            continue
        overhead.append({"key": f"{slug}-{mode}", "point": point, "mode": mode,
                         "eager_ms": round(times["eager"], 3), "graph_ms": round(times["graph"], 3),
                         "cpu_share": round(max(0.0, 1 - times["graph"] / times["eager"]), 3)})
    return wide, long, overhead


def latency_rows():
    """Absolute time per implementation: both runs pooled (2 x 200 samples), mean / p50 / p95 / p99."""
    rows = []
    for regime in ("graph", "eager"):
        runs = [load(V2 / f"paired_{regime}_run{i}.jsonl")[1] for i in (1, 2)]
        keys = sorted(set.intersection(*(set(points) for points in runs)),
                      key=lambda k: (k[1] != 64, k[0], k[2], k[3], MODES.index(k[4])))
        for key in keys:
            heads, dim, batch, length, mode = key
            point, slug = point_label(heads, dim, batch, length), point_slug(heads, dim, batch, length)
            pooled = {impl: np.concatenate([points[key][impl]["samples"] for points in runs])
                      for impl in ("fla", "fused_prep", "fused_strided")}
            base_mean, base_p50 = float(pooled["fla"].mean()), float(np.median(pooled["fla"]))
            for impl, t in pooled.items():
                mean, p50 = float(t.mean()), float(np.median(t))
                p95, p99 = (float(v) for v in np.quantile(t, [0.95, 0.99]))
                rows.append({
                    "key": f"{regime}-{slug}-{mode}-{impl}", "regime": regime, "point": point, "mode": mode,
                    "impl": impl, "samples": int(t.size),
                    "mean_ms": round(mean, 4), "p50_ms": round(p50, 4), "p95_ms": round(p95, 4),
                    "p99_ms": round(p99, 4),
                    "saved_mean_us": round(1000 * (base_mean - mean), 1),
                    "saved_p50_us": round(1000 * (base_p50 - p50), 1),
                    "saved_mean_pct": round(100 * (base_mean - mean) / base_mean, 2),
                })
    return rows


def memory_rows():
    data = json.loads((V2 / "memory.json").read_text())
    rows = []
    for r in data["points"]:
        b, t, h, d = r["shape"]
        label = f"{b}×{t // 1024}K×{h}×{d}"
        fla, strided = r["fla"]["peak_delta_mib"], r["fused_strided"]["peak_delta_mib"]
        rows.append({"key": f"{b}x{t // 1024}kx{h}x{d}-{r['mode']}", "shape": label, "mode": r["mode"], "q_mib": r["q_tensor_mib"],
                     "fla_mib": fla, "fused_prep_mib": r["fused_prep"]["peak_delta_mib"], "fused_strided_mib": strided,
                     "saving_mib": round(fla - strided, 1), "saving_in_q": round((fla - strided) / r["q_tensor_mib"], 2),
                     "saving_pct": round(100 * (fla - strided) / fla, 1)})
    return rows


def tuning_rows():
    runs = [json.loads((V2 / f"tune_prep_ncu_run{i}.json").read_text()) for i in (1, 2, 3)]
    chosen = {32: "8x1", 64: "4x2", 128: "4x1"}
    rows = []
    for d in (32, 64, 128):
        for config in ("16x4", chosen[d]):
            worst = []
            for run in runs:
                group = [s for s in run["shapes"] if s["shape"][3] == d]
                worst.append(round(100 * (max(s["configs"][config]["us"] / s["configs"][s["best"]]["us"]
                                              for s in group) - 1), 1))
            block_rows, warps = config.split("x")
            label = f"{block_rows} {'строки' if block_rows in ('2', '4') else 'строк'} × {warps} warp" + ("" if warps == "1" else "s")
            rows.append({"key": f"d{d}-{config}", "head_dim": d, "config": label,
                         "role": "исходная" if config == "16x4" else "подобранная",
                         "run1_pct": worst[0], "run2_pct": worst[1], "run3_pct": worst[2]})
    return rows


def quality_rows():
    rows = []
    files = {("fused_prep", "mqar"): ROOT / "quality_mqar.json",
             ("fused_prep", "selective_copy"): ROOT / "quality_selective_copy.json",
             ("fused_strided", "mqar"): V2 / "quality_mqar_strided.json",
             ("fused_strided", "selective_copy"): V2 / "quality_selective_copy_strided.json"}
    for (impl, task), path in files.items():
        for r in json.loads(path.read_text())["results"]:
            a, noise = r["fused_vs_native_bf16"], r["native_bf16_vs_fp32"]
            rows.append({"key": f"{impl}-{task}-{r['length']}", "impl": impl, "task": task, "length": r["length"],
                         "answers": a["n"], "acc_fla": round(a["acc_a"], 4), "acc_impl": round(a["acc_b"], 4),
                         "disagreements": a["disagree"], "max_logit_diff": round(a["max_abs"], 3),
                         "bf16_noise": round(noise["max_abs"], 3)})
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    code = Path(__file__).read_text()
    meta = [{"label": "export_dashboard.py", "value": code, "type": "code", "lang": "python"}]
    wide, long, overhead = speed_rows()
    outputs = {
        "speed.json": (wide, "results/gdn_prep/rtx4090/v2/paired_{eager,graph}_run{1,2}.jsonl"),
        "latency.json": (latency_rows(), "results/gdn_prep/rtx4090/v2/paired_{eager,graph}_run{1,2}.jsonl"),
        "details.json": (long, "results/gdn_prep/rtx4090/v2/paired_{eager,graph}_run{1,2}.jsonl"),
        "overhead.json": (overhead, "results/gdn_prep/rtx4090/v2/paired_{eager,graph}_run{1,2}.jsonl"),
        "memory.json": (memory_rows(), "results/gdn_prep/rtx4090/v2/memory.json"),
        "tuning.json": (tuning_rows(), "results/gdn_prep/rtx4090/v2/tune_prep_ncu_run{1,2,3}.json"),
        "quality.json": (quality_rows(), "results/gdn_prep/rtx4090/{,v2/}quality_*.json"),
    }
    for name, (rows, source) in outputs.items():
        (args.out / name).write_text(json.dumps({"rows": rows, "meta": meta + [{"label": "Input", "value": source}]},
                                                ensure_ascii=False))
        print(f"{name}: {len(rows)} rows")


if __name__ == "__main__":
    main()
