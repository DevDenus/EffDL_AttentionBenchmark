"""Train small LMs on synthetic tasks (MQAR, selective copying) in two regimes: comparable parameter count and
comparable state memory. Measures final accuracy, convergence speed and length generalisation.

    python train_synth.py --config configs/synth/synth_v2.yaml               # all runs
    python train_synth.py --config configs/synth/synth_v2.yaml --only mqar --archs gla,mamba2
    python train_synth.py --config configs/synth/synth_v2.yaml --plan        # list runs and exit
    python train_synth.py --config configs/synth/synth_v2.yaml --resume      # skip finished runs

Every run is a subprocess; results/synth/<name>/runs/<run>.json holds config, eval curve, final accuracies at every
eval length, convergence steps, params, state size and timing. synth_report.py builds SYNTH.md and plots.
"""
import argparse
import datetime
import json
import math
import subprocess
import sys
import time
from pathlib import Path

import yaml

from common import ROOT, cap_vram


def load(path, overrides):
    p = Path(path)
    cfg = yaml.safe_load((p if p.is_absolute() else ROOT / p).read_text())
    for o in overrides:
        key, raw = o.split("=", 1)
        node, parts = cfg, key.split(".")
        for k in parts[:-1]:
            node = node[k]
        if parts[-1] not in node:
            sys.exit(f"error: unknown key {key!r}")
        node[parts[-1]] = yaml.safe_load(raw)
    return cfg


# --------------------------------------------------------------------------- run plan

def state_knob(arch, d, budget):
    """Arch params giving `budget` state elements per layer per sample at model width d (None = not possible)."""
    if arch == "swa":
        w = budget // (2 * d)
        return {"window": w, "heads": d // 32, "head_dim": 32} if w >= 1 else None
    if arch == "mamba2":
        n = budget // (2 * d)
        return {"state_size": n, "heads": d // 32, "head_dim": 32} if n >= 1 else None
    if arch in ("gated_deltanet", "kda", "gla", "linear_attn"):
        hd = budget // d
        if hd < 16 or d % hd:
            return None
        return {"heads": d // hd, "head_dim": hd}
    return None


def layer_of(cfg, arch):
    return cfg["archs"][arch].get("layer", arch)


def lr_tag(lr):
    return f"{lr:.0e}".replace("e-0", "e-")


def spec(cfg, run, task, regime, arch, budget=None, params=None, lr=None, stage=None):
    a = cfg["archs"][arch]
    return {"run": run, "task": task, "regime": regime, "arch": arch, "layer": layer_of(cfg, arch), "impl": a["impl"],
            "params": {**a["params"], "layer": layer_of(cfg, arch), **(params or {})}, "budget": budget, "lr": lr,
            "stage": stage}


def sweep_key(r):
    """Ordering of sweep runs: final val loss (ties within 0.01 nat - e.g. all on the same plateau - broken by val
    accuracy, then by the lr closest to 1e-3)."""
    return round(r["val_loss"], 2), -round(r.get("val_acc") or 0, 2), abs(math.log10(r["lr"]) + 3)


def best_lrs(cfg, out):
    """Best lr of every swept arch: lowest final validation loss at the training length among non-diverged runs."""
    best = {}
    sw = cfg["sweep"]
    for arch in sw["archs"]:
        cands = []
        for lr in cfg["train"]["lr_grid"]:
            f = out / "runs" / f"{sw['task']}__params__{arch}__lr{lr_tag(lr)}.json"
            if f.is_file():
                r = json.loads(f.read_text())
                if r["status"] == "ok" and r.get("val_loss") is not None and math.isfinite(r["val_loss"]):
                    cands.append(r)
        if cands:
            best[arch] = min(cands, key=sweep_key)["lr"]
    return best


def plan(cfg, out=None):
    """Protocol v2. Stage sweep: sweep.task, params regime, every lr of train.lr_grid. Stage final: everything else,
    at the best lr of the arch (or of archs[arch].lr_from) picked from the sweep."""
    runs, sw, fin = [], cfg["sweep"], cfg["final"]
    for arch in sw["archs"]:
        for lr in cfg["train"]["lr_grid"]:
            runs.append(spec(cfg, f"{sw['task']}__params__{arch}__lr{lr_tag(lr)}", sw["task"], "params", arch, lr=lr,
                             stage="sweep"))
    best = best_lrs(cfg, out) if out is not None else {}
    lr_of = lambda arch: best.get(cfg["archs"][arch].get("lr_from", arch))  # noqa: E731
    for task, archs in fin.get("params", {}).items():
        for arch in archs:
            runs.append(spec(cfg, f"{task}__params__{arch}", task, "params", arch, lr=lr_of(arch), stage="final"))
    sr = cfg["state_regime"]
    for task, st in fin.get("state", {}).items():
        for budget in st["budgets"]:
            for arch in st["archs"]:
                k = state_knob(layer_of(cfg, arch), sr["d_model"], budget)
                if k is None:
                    continue
                runs.append(spec(cfg, f"{task}__state{budget}__{arch}", task, "state", arch, budget,
                                 {"d_model": sr["d_model"], **k}, lr=lr_of(arch), stage="final"))
    return runs


# --------------------------------------------------------------------------- one run (worker)

def heads_for(arch_params, d, hd, p):
    """heads / head_dim of a params-regime model of width d: d // hd heads of hd, unless the arch fixes them; an arch
    that fixes only `heads` (e.g. a single-head RNN) gets head_dim = d // heads."""
    out = {"heads": d // hd, "head_dim": hd, **p}
    if "heads" in arch_params and "head_dim" not in arch_params:
        out["head_dim"] = d // arch_params["heads"]
    return out


def match_params(torch, cfg, arch, impl, params, vocab, device):
    """d_model whose non-embedding param count is closest to the target (full_attn at ref_d_model by default)."""
    from synth.model import SynthLM
    pr, m = cfg["params_regime"], cfg["model"]
    hd = pr["head_dim"]

    def count(a, i, prm, d):
        p = heads_for(prm, d, hd, {**prm, "d_model": d, **m})
        return SynthLM(a, i, p, vocab, device).non_embedding_params()

    target = pr["target_params"]
    if target is None:
        fa = cfg["archs"]["full_attn"]
        target = count("full_attn", fa["impl"], {**fa["params"], "layer": "full_attn"}, pr["ref_d_model"])
    from layerbench.base import Unsupported

    def gap(d):
        try:
            return abs(count(arch, impl, params, d) - target)
        except Unsupported:  # e.g. GQA kv_heads not dividing d / head_dim heads
            return float("inf")
    best = min(pr["d_candidates"], key=gap)
    torch.cuda.empty_cache()
    return best, target


def run_one(cfg, spec, out_path, save_weights=False):
    import torch
    import torch.nn.functional as F

    from synth.model import SynthLM
    from synth.tasks import make_batch, vocab_size

    dev = torch.device("cuda")
    cap_vram(torch, 0.5)
    t, tr, mcfg = cfg["tasks"][spec["task"]], cfg["train"], cfg["model"]
    V = vocab_size(spec["task"], t)
    p = {**spec["params"], **mcfg}
    target = None
    if spec["regime"] == "params":
        d, target = match_params(torch, cfg, spec["arch"], spec["impl"], spec["params"], V, dev)
        hd = cfg["params_regime"]["head_dim"]
        # heads / head_dim follow d unless the arch fixes them (e.g. NSA needs 16 query heads per KV head)
        p = heads_for(spec["params"], d, hd, {**p, "d_model": d})
    # batch size in the layer params lets adapters prepare shape-specialised kernels up front (FlashRNN JIT build)
    p["batch_size"] = tr["batch_size"]
    lr = spec.get("lr") or tr["lr"]
    torch.manual_seed(cfg["seed"])
    model = SynthLM(spec["arch"], spec["impl"], p, V, dev)
    decay = [q for n, q in model.named_parameters() if q.ndim >= 2 and "embedding" not in n]
    no_decay = [q for n, q in model.named_parameters() if not (q.ndim >= 2 and "embedding" not in n)]
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": tr["weight_decay"]},
                             {"params": no_decay, "weight_decay": 0.0}], lr=lr, betas=(0.9, 0.98))
    S, W = tr["steps"], tr["warmup_steps"]
    D = int(round(tr.get("decay_frac", 0.15) * S))  # WSD: length of the final linear decay
    decay_start = [S - D]  # moved earlier on success (early stop: decay, then stop)

    def mult(s):
        if s < W:
            return (s + 1) / W
        return 1.0 if s < decay_start[0] else max(0.0, 1 - (s - decay_start[0]) / max(1, D))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, mult)
    ac = lambda: torch.autocast("cuda", dtype=torch.bfloat16, enabled=tr["bf16"])  # noqa: E731

    gen = torch.Generator(device=dev).manual_seed(cfg["seed"])
    egen = torch.Generator(device=dev).manual_seed(cfg["seed"] + 1)
    batches = lambda L, g: [make_batch(spec["task"], t, tr["batch_size"], L, dev, g)  # noqa: E731
                            for _ in range(tr["eval_batches"])]
    # validation (seed + 1, training length) selects lr and drives the curve; test (seed + 2) is reported
    valset = {t["seq_len"]: batches(t["seq_len"], egen)}
    tgen = torch.Generator(device=dev).manual_seed(cfg["seed"] + 2)
    evalsets = {L: batches(L, tgen) for L in t["eval_lens"]}

    @torch.no_grad()
    def evaluate(L, sets=None):
        model.eval()
        hit = tot = 0
        loss = 0.0
        for x, y in (sets or evalsets)[L]:
            with ac():
                logits = model(x)
            m = y != -100
            hit += (logits.argmax(-1)[m] == y[m]).sum().item()
            tot += m.sum().item()
            loss += F.cross_entropy(logits.float()[m], y[m], reduction="sum").item()
        model.train()
        return hit / tot, loss / tot

    curve, conv = [], {str(th): None for th in tr["thresholds"]}
    t_train, t0 = 0.0, time.time()
    model.train()
    status, stop_reason, hits = "ok", "max_steps", 0
    es = tr.get("early_stop") or {}
    bad_loss = math.log(V) + tr.get("diverge_margin", 1.0)  # eval loss this far above uniform guessing = diverged
    last = S
    for step in range(1, S + 1):
        x, y = make_batch(spec["task"], t, tr["batch_size"], t["seq_len"], dev, gen)
        torch.cuda.synchronize()
        ts = time.perf_counter()
        with ac():
            logits = model(x)
        loss = F.cross_entropy(logits.float().view(-1, V), y.view(-1), ignore_index=-100)
        if not torch.isfinite(loss):
            status, stop_reason = "diverged", "non-finite loss"
            break
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), tr["grad_clip"])
        opt.step()
        sched.step()
        torch.cuda.synchronize()
        t_train += time.perf_counter() - ts
        if step % tr["eval_every"] == 0 or step == last:
            acc, el = evaluate(t["seq_len"], valset)
            curve.append({"step": step, "train_loss": loss.item(), "eval_acc": acc, "eval_loss": el,
                          "lr": opt.param_groups[0]["lr"], "train_time_s": t_train})
            for th in tr["thresholds"]:
                if conv[str(th)] is None and acc >= th:
                    conv[str(th)] = step
            print(f"[{spec['run']}] step {step} lr {opt.param_groups[0]['lr']:.2e} loss {loss.item():.4f} "
                  f"val_loss {el:.4f} val_acc {acc:.4f}", flush=True)
            if not math.isfinite(el) or el > bad_loss:
                status, stop_reason = "diverged", f"val loss {el:.2f} > ln V + margin"
                break
            hits = hits + 1 if es and acc >= es["acc"] else 0
            if es and hits >= es["patience"] and last == S:
                # success: decay now (WSD) and stop at the end of the decay
                stop_reason = f"success at step {step}"
                if step < decay_start[0]:
                    decay_start[0] = step
                    last = min(S, step + D)
        if step >= last:
            break
    val_acc, val_loss = evaluate(t["seq_len"], valset) if status == "ok" else (None, None)
    final = {}
    for L in t["eval_lens"]:
        try:
            final[str(L)] = evaluate(L)[0]
        except torch.OutOfMemoryError:
            final[str(L)] = None
    model.eval()
    with ac():
        x = evalsets[t["seq_len"]][0][0][:4]
        state = model.state_bytes(x)
    res = {"run": spec["run"], "task": spec["task"], "regime": spec["regime"], "arch": spec["arch"],
           "impl": spec["impl"], "budget": spec["budget"], "params": p, "status": status,
           "non_embedding_params": model.non_embedding_params(), "target_params": target,
           "total_params": sum(q.numel() for q in model.parameters()),
           "state_bytes_per_sample": state, "state_elems_per_layer": spec["budget"],
           "curve": curve, "converged_step": conv, "lr": lr, "layer": spec.get("layer", spec["arch"]),
           "stage": spec.get("stage"), "stop_reason": stop_reason, "steps_done": step, "val_acc": val_acc,
           "val_loss": val_loss, "final_acc": final, "train_time_s": t_train,
           "wall_time_s": time.time() - t0, "task_cfg": t, "train_cfg": tr,
           "gpu": torch.cuda.get_device_name(0), "torch": torch.__version__,
           "end_time": datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")}
    Path(out_path).write_text(json.dumps(res, indent=1))
    if save_weights:  # final weights, e.g. for experiments/gdn_prep/compare_quality.py
        weights = Path(out_path).parent.parent / "weights"
        weights.mkdir(exist_ok=True)
        torch.save(model.state_dict(), weights / f"{spec['run']}.pt")


# --------------------------------------------------------------------------- orchestrator

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/synth/synth_v2.yaml")
    ap.add_argument("--set", dest="overrides", action="append", default=[], metavar="KEY=VALUE")
    ap.add_argument("--only", default=None, help="comma-separated tasks")
    ap.add_argument("--archs", default=None, help="comma-separated archs")
    ap.add_argument("--regimes", default=None, help="params,state")
    ap.add_argument("--plan", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--stage", default=None, help="protocol v2: sweep | final (default: both, sweep first)")
    ap.add_argument("--save-weights", action="store_true", help="save final model weights to <out>/weights/<run>.pt")
    ap.add_argument("--worker", default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    cfg = load(a.config, a.overrides)
    out = Path(a.out_dir).resolve() if a.out_dir else ROOT / "results" / "synth" / cfg["name"]
    (out / "runs").mkdir(parents=True, exist_ok=True)
    runs = plan(cfg, out)
    if a.worker:
        run_one(cfg, next(r for r in runs if r["run"] == a.worker), out / "runs" / f"{a.worker}.json", a.save_weights)
        return

    def select(rs):
        for key, field in ((a.only, "task"), (a.archs, "arch"), (a.regimes, "regime"), (a.stage, "stage")):
            if key:
                rs = [r for r in rs if r[field] in key.split(",")]
        return rs

    runs = select(runs)
    if a.plan:
        for r in runs:
            print(r["run"], f"lr={r.get('lr')}", r["params"])
        print(f"{len(runs)} runs")
        return
    if not a.report_only:
        (out / "synth_config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
        log = open(out / "train.log", "a")

        def say(msg):
            msg = f"[{datetime.datetime.now():%F %T}] {msg}"
            print(msg, flush=True)
            log.write(msg + "\n")
            log.flush()

        def execute(rs):
            for i, r in enumerate(rs, 1):
                if a.resume and (out / "runs" / f"{r['run']}.json").is_file():
                    continue
                if r.get("stage") == "final" and r.get("lr") is None:
                    say(f"SKIP {r['run']}: no best lr (sweep of its arch has no finished non-diverged run)")
                    continue
                say(f"({i}/{len(rs)}) start {r['run']} lr={r.get('lr')}")
                cmd = [sys.executable, str(Path(__file__).resolve()), "--config", a.config, "--worker", r["run"],
                       "--out-dir", str(out)] + sum((["--set", o] for o in a.overrides), [])
                if a.save_weights:
                    cmd.append("--save-weights")
                t0 = time.time()
                rc = subprocess.run(cmd, cwd=ROOT).returncode
                say(f"{'done' if rc == 0 else f'FAIL (exit {rc})'} {r['run']} ({time.time() - t0:.0f} s)")

        # the final stage depends on the sweep: run the sweep, then re-plan with the picked lrs
        execute([r for r in runs if r["stage"] == "sweep"])
        if a.stage != "sweep":
            say(f"best lr: {best_lrs(cfg, out)}")
            execute([r for r in select(plan(cfg, out)) if r["stage"] == "final"])
    from synth_report import write_report
    print(f"wrote {write_report(out)}")


if __name__ == "__main__":
    main()
