"""Layer benchmark: forward / train (fwd + bwd) / prefill / decode of randomly initialised sequence-mixing layers.

    python bench_layers.py --config configs/layers/rtx4090.yaml
    python bench_layers.py --config configs/layers/rtx4090.yaml --only full_attn-mha,mamba2 --impls fa2,fla
    python bench_layers.py --config configs/layers/rtx4090.yaml --resume      # skip finished combos
    python bench_layers.py --config configs/layers/rtx4090.yaml --report-only

Every (layer, implementation) runs in its own subprocess (clean VRAM and compile caches, process-wide kernel swaps,
a CUDA crash does not stop the run). Records go to results/layers/<name>/raw/<layer>__<impl>.jsonl as they are
measured; layer_report.py aggregates them into points.csv, LAYERS.md and plots.
The layer interface is layerbench/base.py (LayerAdapter): any adapter can be benchmarked.
"""
import argparse
import datetime
import gc
import json
import math
import platform
import subprocess
import sys
import time
import traceback
from pathlib import Path

import yaml

from common import ROOT, cap_vram

MONOTONIC = {"seq_len", "batch_size"}
DTYPES = {"bfloat16", "float16", "float32"}


# --------------------------------------------------------------------------- config / plan

def set_key(cfg, item):
    key, raw = item.split("=", 1)
    parts, node = key.split("."), cfg
    for k in parts[:-1]:
        node = node[k]
    if parts[-1] not in node:
        sys.exit(f"error: unknown config key {key!r}")
    node[parts[-1]] = yaml.safe_load(raw)


def load(path, overrides):
    p = Path(path)
    cfg = yaml.safe_load((p if p.is_absolute() else ROOT / p).read_text())
    for o in overrides:
        set_key(cfg, o)
    if cfg["dtype"] not in DTYPES:
        sys.exit(f"error: dtype must be one of {DTYPES}")
    return cfg


def combos(cfg):
    out = []
    for spec in cfg["layers"]:
        label = spec.get("name") or (f"{spec['arch']}-{spec['variant']}" if spec.get("variant") else spec["arch"])
        for impl in spec["impls"]:
            out.append({"layer": label, "arch": spec["arch"], "variant": spec.get("variant"), "impl": impl,
                        "params": spec.get("params") or {}, "sweeps": {**cfg["sweeps"], **(spec.get("sweeps") or {})}})
    labels = [c["layer"] + "__" + c["impl"] for c in out]
    if len(set(labels)) != len(labels):
        sys.exit("error: duplicate layer/impl labels; give layers distinct 'variant' or 'name'")
    return out


def point_params(cfg, combo, sweep, value):
    p = {**cfg["base"], **combo["params"], **(sweep.get("fixed") or {}), sweep["axis"]: value}
    if "d_model" not in p or p.get("d_model") is None:
        p["d_model"] = p["heads"] * p["head_dim"]
    return p


# --------------------------------------------------------------------------- measurement

def stats(torch, times_ms):
    t = torch.tensor(times_ms, dtype=torch.float64)
    return {"iters": len(times_ms), "latency_ms_mean": t.mean().item(),
            "latency_ms_std": t.std().item() if len(times_ms) > 1 else 0.0,
            "latency_ms_median": t.median().item(), "latency_ms_p90": t.quantile(0.9).item(),
            "latency_ms_min": t.min().item()}


def nbytes(ts):
    return sum(t.numel() * t.element_size() for t in ts)


def timed_loop(torch, body, n_marks, timing, max_warmup=None):
    """GPU timing with CUDA events, no host synchronisation inside the timed loop.

    body(marks) runs one iteration and records marks[0..n_marks-1] (CUDA events) at its phase boundaries; with
    marks=None it just runs. Warmup: at least `warmup` iterations and `warmup_seconds` of wall time (lets kernels
    autotune / compile and the GPU raise its clocks). The number of timed iterations is chosen from the warmup speed
    to fit `max_seconds_per_point` (between min_iters and iters). Returns per-iteration phase durations in ms,
    the slowest warmup iteration in s and the number of warmup iterations.
    Per-iteration host syncs are avoided on purpose: under WSL2 a cudaDeviceSynchronize round trip alone costs
    up to ~1.5 ms and jumps between modes, which swamped sub-millisecond layers in the first version."""
    sync = torch.cuda.synchronize
    sync()
    t_start, w, slowest = time.perf_counter(), 0, 0.0
    while True:
        ts = time.perf_counter()
        body(None)
        sync()
        dt = time.perf_counter() - ts
        slowest, w = max(slowest, dt), w + 1
        if dt > timing["too_slow_seconds"] or (max_warmup is not None and w >= max_warmup):
            break
        if w >= timing["warmup"] and time.perf_counter() - t_start >= timing["warmup_seconds"]:
            break
    est = dt
    n = timing["iters"] if est <= 0 else min(timing["iters"], int(timing["max_seconds_per_point"] / est))
    n = max(timing["min_iters"], n)
    marks = [[torch.cuda.Event(enable_timing=True) for _ in range(n_marks)] for _ in range(n)]
    for i in range(n):
        body(marks[i])
    sync()
    return [[mk[j].elapsed_time(mk[j + 1]) for j in range(n_marks - 1)] for mk in marks], slowest, w


def measure(torch, adapter, mode, p, timing, dtype):
    """Returns the record fields of one (point, mode). Peak VRAM is relative to what is allocated before the
    mode starts (weights, inputs; for decode also the prefilled cache) and absolute."""
    dev = adapter.device
    B, T, d = p["batch_size"], p["seq_len"], p["d_model"]
    sync = torch.cuda.synchronize
    gen = torch.Generator(device=dev).manual_seed(1234)
    rec, st = {}, None
    if mode == "decode":
        cap = timing["decode_max_steps"]
        x = torch.randn(B, T, d, device=dev, dtype=dtype, generator=gen)
        xs = torch.randn(B, cap, 1, d, device=dev, dtype=dtype, generator=gen)
        adapter.module.eval()
        with torch.inference_mode():
            _, state = adapter.prefill(x, extra=cap)
            del x
            sync()
            base = torch.cuda.memory_allocated()
            torch.cuda.reset_peak_memory_stats()
            step = [0]

            def body(mk):
                nonlocal state
                if mk:
                    mk[0].record()
                _, state = adapter.decode(xs[:, step[0]], state)
                if mk:
                    mk[1].record()
                step[0] += 1
            timing_d = {**timing, "iters": min(timing["iters"], cap // 2)}
            durs, slowest, w = timed_loop(torch, body, 2, timing_d, max_warmup=cap - timing_d["iters"])
            st = adapter.state_tensors(state)
        times = [x[0] for x in durs]
        rec.update(stats(torch, times))
        rec["tokens_per_s"] = B / (rec["latency_ms_median"] / 1000)
        rec["context_len_end"] = T + step[0]
    elif mode in ("forward", "prefill"):
        x = torch.randn(B, T, d, device=dev, dtype=dtype, generator=gen)
        adapter.module.eval()
        sync()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()
        last = [None]
        with torch.inference_mode():
            def body(mk):
                if mk:
                    mk[0].record()
                if mode == "forward":
                    adapter.forward(x)
                else:
                    last[0] = adapter.prefill(x)[1]
                if mk:
                    mk[1].record()
            durs, slowest, w = timed_loop(torch, body, 2, timing)
            if mode == "prefill":
                st = adapter.state_tensors(last[0])
        rec.update(stats(torch, [x[0] for x in durs]))
        rec["tokens_per_s"] = B * T / (rec["latency_ms_median"] / 1000)
    else:  # train
        m = adapter.module
        m.train()
        x = torch.randn(B, T, d, device=dev, dtype=dtype, generator=gen, requires_grad=True)
        gy = torch.randn(B, T, d, device=dev, dtype=dtype, generator=gen)
        sync()
        base = torch.cuda.memory_allocated()
        torch.cuda.reset_peak_memory_stats()

        def body(mk):
            for q in m.parameters():
                q.grad = None
            x.grad = None
            if mk:
                mk[0].record()
            y = adapter.forward(x)
            if mk:
                mk[1].record()
            y.backward(gy)
            if mk:
                mk[2].record()
        durs, slowest, w = timed_loop(torch, body, 3, timing)
        rec.update(stats(torch, [a + b for a, b in durs]))
        fw = torch.tensor([a for a, _ in durs], dtype=torch.float64)
        bw = torch.tensor([b for _, b in durs], dtype=torch.float64)
        rec.update(fwd_ms_mean=fw.mean().item(), bwd_ms_mean=bw.mean().item(),
                   fwd_ms_median=fw.median().item(), bwd_ms_median=bw.median().item())
        rec["tokens_per_s"] = B * T / (rec["latency_ms_median"] / 1000)
        for q in m.parameters():
            q.grad = None
    peak = torch.cuda.max_memory_allocated()
    rec.update(peak_vram_bytes=peak, peak_delta_bytes=peak - base, baseline_vram_bytes=base,
               slowest_iter_s=slowest, warmup_iters=w, timer="cuda_events")
    if st is not None:
        rec["state_bytes_per_sample"] = nbytes(st) / B
        rec["state_dtype"] = "/".join(sorted({str(t.dtype).replace("torch.", "") for t in st}))
    return rec


def run_worker(cfg, combo, out_path):
    import torch
    from layerbench.base import Unsupported, make_adapter

    torch.backends.cuda.matmul.allow_tf32 = True
    dev = torch.device("cuda")
    vram_cap = cap_vram(torch, cfg.get("vram_headroom_gb", 0.5))
    dtype = getattr(torch, cfg["dtype"])
    timing = cfg["timing"]
    # resume: keep the points already recorded (a worker restarted after a fatal CUDA error continues after it)
    done_keys = set()
    if Path(out_path).is_file():
        for line in Path(out_path).read_text().splitlines():
            r = json.loads(line)
            if r["kind"] == "point":
                done_keys.add((r["sweep"], r["value"], r["mode"]))
    f = open(out_path, "a")

    def emit(r):
        f.write(json.dumps(r, ensure_ascii=False) + "\n")
        f.flush()

    head = {"layer": combo["layer"], "arch": combo["arch"], "variant": combo["variant"], "impl": combo["impl"]}
    if not done_keys:
        emit({"kind": "meta", **head, "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
              "python": platform.python_version(), "dtype": cfg["dtype"], "vram_cap_bytes": vram_cap,
              "start_time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")})
    cache = {}  # identical param sets across sweeps are measured once
    for sname, sweep in combo["sweeps"].items():
        skip = {}  # mode -> reason, for monotonic axes after OOM / slow
        for value in sorted(sweep["values"]):
            p = point_params(cfg, combo, sweep, value)
            key = json.dumps(p, sort_keys=True)
            adapter, build_err = None, None
            for mode in cfg["modes"]:
                rec = {"kind": "point", **head, "sweep": sname, "axis": sweep["axis"], "value": value,
                       "mode": mode, "params": p}
                if (sname, value, mode) in done_keys:
                    continue
                if (key, mode) in cache:
                    rec.update(cache[(key, mode)], reused=True)
                elif mode in skip or (mode == "decode" and "prefill" in skip):
                    rec.update(status="skipped", reason=skip.get(mode) or skip["prefill"])
                else:
                    try:
                        if adapter is None and build_err is None:
                            torch.manual_seed(cfg["seed"])
                            try:
                                adapter = make_adapter(combo["arch"], p, combo["impl"], dev, dtype)
                            except Unsupported as e:
                                build_err = str(e)
                        if build_err is not None:
                            rec.update(status="unsupported", reason=build_err)
                        else:
                            r = measure(torch, adapter, mode, p, timing, dtype)
                            r["weights_bytes"] = nbytes(list(adapter.module.parameters()) + list(adapter.module.buffers()))
                            r["num_params"] = sum(q.numel() for q in adapter.module.parameters())
                            rec.update(status="ok", **r)
                            if r["slowest_iter_s"] > timing["too_slow_seconds"] and sweep["axis"] in MONOTONIC:
                                skip[mode] = f"slower than {timing['too_slow_seconds']} s/iter at {sweep['axis']}={value}"
                    except Unsupported as e:
                        rec.update(status="unsupported", reason=str(e))
                    except torch.OutOfMemoryError:
                        rec.update(status="oom")
                        if sweep["axis"] in MONOTONIC:
                            skip[mode] = f"OOM at {sweep['axis']}={value}"
                    except Exception as e:  # noqa: BLE001
                        msg = f"{type(e).__name__}: {str(e)[:400]}"
                        rec.update(status="error", reason=msg)
                        if "CUDA error" in str(e) or "illegal memory" in str(e) or "device-side assert" in str(e):
                            emit(rec)
                            raise
                    cache[(key, mode)] = {k: v for k, v in rec.items()
                                          if k not in ("kind", "sweep", "axis", "value", "mode", "params", "layer",
                                                       "arch", "variant", "impl")}
                emit(rec)
                gc.collect()
                torch.cuda.empty_cache()
                s = rec["status"]
                info = (f"{rec['latency_ms_mean']:.3f} ms, peak +{rec['peak_delta_bytes'] / 2 ** 30:.2f} GB"
                        if s == "ok" else rec.get("reason", ""))
                print(f"[{combo['layer']}/{combo['impl']}] {sname}={value} {mode}: {s} {info}", flush=True)
            del adapter
            gc.collect()
            torch.cuda.empty_cache()
    emit({"kind": "done", **head, "end_time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")})
    f.close()


# --------------------------------------------------------------------------- orchestrator

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/layers/rtx4090.yaml")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--only", default=None, help="comma-separated layer labels (e.g. full_attn-mha,mamba2)")
    ap.add_argument("--impls", default=None, help="comma-separated implementations")
    ap.add_argument("--resume", action="store_true", help="skip combos whose raw file already has a 'done' record")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()

    cfg = load(a.config, a.overrides)
    out = Path(a.out_dir).resolve() if a.out_dir else ROOT / "results" / "layers" / cfg["name"]
    raw = out / "raw"
    raw.mkdir(parents=True, exist_ok=True)
    todo = combos(cfg)
    fname = lambda c: raw / f"{c['layer']}__{c['impl']}.jsonl"  # noqa: E731

    if a.worker:
        c = next(c for c in todo if f"{c['layer']}__{c['impl']}" == a.worker)
        run_worker(cfg, c, fname(c))
        return
    if not a.report_only:
        if a.only:
            want = set(a.only.split(","))
            todo = [c for c in todo if c["layer"] in want or c["arch"] in want]
        if a.impls:
            want = set(a.impls.split(","))
            todo = [c for c in todo if c["impl"] in want]
        if a.resume:
            todo = [c for c in todo if not (fname(c).is_file() and '"kind": "done"' in fname(c).read_text())]
        (out / "bench_config.yaml").write_text(yaml.safe_dump(
            {**cfg, "cli": {"overrides": a.overrides, "only": a.only, "impls": a.impls}}, sort_keys=False))
        log = open(out / "bench.log", "a")
        for i, c in enumerate(todo, 1):
            tag = f"{c['layer']}__{c['impl']}"
            msg = f"[{datetime.datetime.now():%F %T}] ({i}/{len(todo)}) start {tag}"
            print(msg, flush=True)
            log.write(msg + "\n")
            log.flush()
            cmd = [sys.executable, str(Path(__file__).resolve()), "--config", a.config, "--worker", tag,
                   "--out-dir", str(out)] + sum((["--set", o] for o in a.overrides), [])
            t0 = time.time()
            if fname(c).is_file() and not a.resume:
                fname(c).unlink()  # fresh run of this combo; with --resume a partial combo continues
            for attempt in range(4):  # restart after a fatal CUDA error; recorded points are skipped
                rc = subprocess.run(cmd, cwd=ROOT).returncode
                if rc == 0:
                    break
                log.write(f"[{datetime.datetime.now():%F %T}] worker {tag} exited {rc}, restart {attempt + 1}\n")
                log.flush()
            msg = (f"[{datetime.datetime.now():%F %T}] {'done' if rc == 0 else f'FAIL (exit {rc})'} {tag} "
                   f"({time.time() - t0:.0f} s)")
            print(msg, flush=True)
            log.write(msg + "\n")
            log.flush()
    from layer_report import write_report
    print(f"wrote {write_report(out)}")


if __name__ == "__main__":
    main()
