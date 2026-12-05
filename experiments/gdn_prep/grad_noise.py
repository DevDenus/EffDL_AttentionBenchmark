"""Gradient error of the fused implementations vs stock FLA in BF16, against the BF16 error of stock FLA itself.

python -m experiments.gdn_prep.grad_noise --out results/gdn_prep/rtx4090/v2/grad_noise.json

This is the evidence behind the gradient criterion in verify_cuda.assert_grad_close. For several seeds and the
chunk-boundary lengths of verify_cuda (4 heads x 32), the gradients of the input and every parameter are compared:
  fused_prep / fused_strided vs stock FLA, all BF16 with the same weights and inputs
  stock FLA BF16 vs stock FLA FP32 - the error BF16 itself introduces
Reported per seed: the worst relative L2 error over all gradients and the share of element-wise outliers under
verify_cuda's old element-wise tolerance (rtol 3e-2, atol 3e-3).
"""

import argparse
import json
from pathlib import Path

import torch

from layerbench.base import make_adapter

from .adapter import ADAPTER

LENGTHS = (63, 64, 65, 127, 128, 129)
PARAMS = {"heads": 4, "head_dim": 32, "d_model": 128}


def gradients(adapter, x, incoming):
    dtype = next(adapter.module.parameters()).dtype
    inp = x.to(dtype).requires_grad_()
    named = dict(adapter.module.named_parameters())
    grads = torch.autograd.grad(adapter.forward(inp), (inp, *named.values()), incoming.to(dtype))
    return dict(zip(["input", *named], (g.float() for g in grads), strict=True))


def compare(actual, expected):
    worst, outliers, total = 0.0, 0, 0
    for name, want in expected.items():
        got = actual[name]
        worst = max(worst, ((got - want).norm() / want.norm().clamp_min(1e-12)).item())
        outliers += int((~torch.isclose(got, want, rtol=3e-2, atol=3e-3)).sum())
        total += want.numel()
    return worst, outliers, total


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--seeds", type=int, default=8)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows = []
    print("seed | worst relative L2 error: fused_prep / fused_strided / stock BF16 vs FP32 | outlier share, same order")
    for seed in range(args.seeds):
        torch.manual_seed(seed)
        reference = make_adapter(ADAPTER, PARAMS, "fla", "cuda", torch.float32)
        weights = reference.module.state_dict()
        adapters = {}
        for impl in ("fla", "fused_prep", "fused_strided"):
            adapters[impl] = make_adapter(ADAPTER, PARAMS, impl, "cuda", torch.bfloat16)
            adapters[impl].module.load_state_dict(weights)
        for adapter in (reference, *adapters.values()):
            adapter.module.train()
        acc = {key: [0.0, 0, 0] for key in ("fused_prep", "fused_strided", "bf16_vs_fp32")}
        for length in LENGTHS:
            x = torch.randn((1, length, PARAMS["d_model"]), device="cuda")
            incoming = torch.randn_like(x)
            grads = {impl: gradients(adapter, x, incoming) for impl, adapter in adapters.items()}
            pairs = {"fused_prep": (grads["fused_prep"], grads["fla"]),
                     "fused_strided": (grads["fused_strided"], grads["fla"]),
                     "bf16_vs_fp32": (grads["fla"], gradients(reference, x, incoming))}
            for key, (actual, expected) in pairs.items():
                worst, outliers, total = compare(actual, expected)
                acc[key] = [max(acc[key][0], worst), acc[key][1] + outliers, acc[key][2] + total]
        row = {"seed": seed, **{key: {"worst_rel_l2": v[0], "outlier_share": v[1] / v[2]} for key, v in acc.items()}}
        rows.append(row)
        keys = ("fused_prep", "fused_strided", "bf16_vs_fp32")
        print(f"{seed} | " + " / ".join(f"{row[k]['worst_rel_l2']:.2e}" for k in keys) + " | "
              + " / ".join(f"{row[k]['outlier_share']:.2e}" for k in keys))
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"lengths": LENGTHS, "params": PARAMS, "seeds": rows}, indent=1) + "\n")


if __name__ == "__main__":
    main()
