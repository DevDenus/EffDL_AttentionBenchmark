"""Correctness check of the layer adapters (run before benchmarking):
  1. every implementation of a layer gives the same forward output as the first one (same seed -> same weights);
  2. prefill(x[:, :T-n]) + n decode steps reproduces forward(x)[:, T-n:] (decode path and state are right);
  3. train mode: backward runs and gives finite input grads.
Each implementation runs in its own subprocess (the torch impl of fla layers swaps kernels process-wide).

    python check_layers.py [--config configs/layers/rtx4090.yaml] [--only mla,gla]
"""
import argparse
import json
import subprocess
import sys
import tempfile
from pathlib import Path

from bench_layers import combos, load
from common import ROOT

SMALL = {"batch_size": 2, "seq_len": 256, "heads": 16, "head_dim": 64, "d_model": 1024}
SMALL_ARCH = {"swa": {"window": 64}, "nsa": {"block_counts": 2, "window": 64}}
N_DEC = 8
# Known cross-implementation differences (reported as "warn", not failures)
KNOWN = {"nsa": "fla parallel_nsa and its naive reference use different top-k block-selection rules "
                 "(identical when every block is selected; each impl is self-consistent in prefill/decode)"}


def worker(arch, params, impl, out):
    import torch
    from layerbench.base import Unsupported, make_adapter
    torch.manual_seed(0)
    dev = torch.device("cuda")
    res = {}
    try:
        a = make_adapter(arch, params, impl, dev, torch.bfloat16)
    except Unsupported as e:
        json.dump({"unsupported": str(e)}, open(out + ".json", "w"))
        return
    g = torch.Generator(device=dev).manual_seed(1)
    B, T, d = params["batch_size"], params["seq_len"], params["d_model"]
    x = torch.randn(B, T, d, device=dev, dtype=torch.bfloat16, generator=g)
    a.module.eval()
    with torch.inference_mode():
        y = a.forward(x).float()
        try:
            yp, st = a.prefill(x[:, :T - N_DEC], extra=N_DEC)
            ys = []
            for i in range(N_DEC):
                yt, st = a.decode(x[:, T - N_DEC + i:T - N_DEC + i + 1], st)
                ys.append(yt.float())
            yd = torch.cat(ys, 1)
            ref = y[:, T - N_DEC:]
            res["prefill_err"] = ((yp.float() - y[:, :T - N_DEC]).norm() / y[:, :T - N_DEC].norm()).item()
            res["decode_err"] = ((yd - ref).norm() / ref.norm()).item()
            res["state_bytes_per_sample"] = sum(t.numel() * t.element_size() for t in a.state_tensors(st)) / B
        except Unsupported as e:
            res["decode_unsupported"] = str(e)
    a.module.train()
    xg = x.clone().requires_grad_(True)
    try:
        a.forward(xg).float().square().mean().backward()
        res["grad_finite"] = bool(torch.isfinite(xg.grad).all())
    except Unsupported as e:
        res["train_unsupported"] = str(e)
    torch.save(y.cpu(), out + ".pt")
    json.dump(res, open(out + ".json", "w"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/layers/rtx4090.yaml")
    ap.add_argument("--only", default=None)
    ap.add_argument("--worker", nargs=4, default=None, help=argparse.SUPPRESS)
    a = ap.parse_args()
    if a.worker:
        arch, params, impl, out = a.worker
        worker(arch, json.loads(params), impl, out)
        return
    import torch
    cfg = load(a.config, [])
    groups = {}
    for c in combos(cfg):
        if a.only and c["layer"] not in a.only.split(",") and c["arch"] not in a.only.split(","):
            continue
        groups.setdefault(c["layer"], []).append(c)
    tmp = tempfile.mkdtemp(prefix="check_layers_")
    ok_all = True
    for layer, cs in groups.items():
        ref = None
        for c in cs:
            p = {**SMALL, **{k: v for k, v in c["params"].items()}, **SMALL_ARCH.get(c["arch"], {})}
            out = f"{tmp}/{layer}__{c['impl']}"
            r = subprocess.run([sys.executable, str(Path(__file__).resolve()), "--worker", c["arch"], json.dumps(p), c["impl"], out],
                               cwd=ROOT, capture_output=True, text=True)
            if r.returncode or not Path(out + ".json").is_file():
                ok_all = False
                print(f"FAIL  {layer:16s} {c['impl']:6s} crashed: {(r.stderr or r.stdout).strip().splitlines()[-1:]}")
                continue
            res = json.load(open(out + ".json"))
            if "unsupported" in res:
                print(f"skip  {layer:16s} {c['impl']:6s} unsupported: {res['unsupported']}")
                continue
            y = torch.load(out + ".pt")
            if ref is None:
                ref, ref_impl = y, c["impl"]
            res["vs_" + ref_impl] = ((y - ref).norm() / ref.norm()).item()
            bad = [k for k in ("prefill_err", "decode_err", "vs_" + ref_impl) if res.get(k, 0) > 0.05]
            if bad == ["vs_" + ref_impl] and c["arch"] in KNOWN:
                print(f"warn  {layer:16s} {c['impl']:6s} vs_{ref_impl}={res['vs_' + ref_impl]:.2e}: {KNOWN[c['arch']]}")
                bad = []
            if res.get("grad_finite") is False:
                bad.append("grad")
            ok_all &= not bad
            print(f"{'FAIL' if bad else 'ok':5s} {layer:16s} {c['impl']:6s} "
                  + " ".join(f"{k}={v:.2e}" if isinstance(v, float) else f"{k}={v}" for k, v in res.items()))
    print("ALL OK" if ok_all else "SOME CHECKS FAILED")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
