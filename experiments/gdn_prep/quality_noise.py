"""Quality A/B of a fused implementation vs stock FLA on a trained synthetic model, with the BF16 noise floor.

python -m experiments.gdn_prep.quality_noise --task mqar --checkpoint weights.pt --impl fused_strided --out out.json

Unlike compare_quality.py, nothing aborts on an element-wise tolerance. For every eval length of the task, over the
protocol's test batches (seed + 2), three comparisons are recorded:
  fused_vs_native_bf16 - fused vs stock, both under BF16 autocast as in training: accuracy of each, answer
                         disagreements, max |logit diff| and the share of logits outside compare_quality's tolerance
  native_bf16_vs_fp32  - stock BF16 vs stock FP32 (autocast off): the noise BF16 itself adds
  fused_vs_native_fp32 - fused vs stock, both FP32: kernel exactness without BF16 rounding
In each comparison "a" is the reference and "b" the one compared with it.
"""

import argparse
import json
from pathlib import Path

import torch
import yaml

from synth.model import SynthLM
from synth.tasks import make_batch, vocab_size

from .adapter import ADAPTER


def stats(a, b, y):
    a, b = a.float(), b.float()
    outside = ~torch.isclose(b, a, rtol=2e-2, atol=2e-2)
    return {"acc_a": (a.argmax(-1) == y).float().mean().item(), "acc_b": (b.argmax(-1) == y).float().mean().item(),
            "disagree": int((a.argmax(-1) != b.argmax(-1)).sum()), "max_abs": (a - b).abs().max().item(),
            "fail_frac": outside.float().mean().item(), "n": int(y.numel())}


def merge(total, batch):
    if not total:
        return dict(batch)
    n = total["n"] + batch["n"]
    weighted = lambda key: (total[key] * total["n"] + batch[key] * batch["n"]) / n  # noqa: E731
    return {"acc_a": weighted("acc_a"), "acc_b": weighted("acc_b"), "disagree": total["disagree"] + batch["disagree"],
            "max_abs": max(total["max_abs"], batch["max_abs"]), "fail_frac": weighted("fail_frac"), "n": n}


@torch.inference_mode()
def compare(task, checkpoint, impl, config):
    cfg = yaml.safe_load(config.read_text())
    task_cfg, train_cfg = cfg["tasks"][task], cfg["train"]
    params = {"layer": ADAPTER, "d_model": 128, "heads": 4, "head_dim": 32, **cfg["model"]}
    device = torch.device("cuda")
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if isinstance(weights, dict) and "state_dict" in weights:
        weights = weights["state_dict"]
    native, fused = (SynthLM("gated_deltanet", name, params, vocab_size(task, task_cfg), device).eval()
                     for name in ("fla", impl))
    native.load_state_dict(weights, strict=True)
    fused.load_state_dict(weights, strict=True)
    rng = torch.Generator(device=device).manual_seed(cfg["seed"] + 2)
    results = []
    for length in task_cfg["eval_lens"]:
        res = {"fused_vs_native_bf16": {}, "native_bf16_vs_fp32": {}, "fused_vs_native_fp32": {}}
        for _ in range(train_cfg["eval_batches"]):
            x, y = make_batch(task, task_cfg, train_cfg["batch_size"], length, device, rng)
            mask = y != -100
            with torch.autocast("cuda", dtype=torch.bfloat16):
                native_bf16, fused_bf16 = native(x)[mask], fused(x)[mask]
            native_fp32, fused_fp32 = native(x)[mask], fused(x)[mask]
            target = y[mask]
            res["fused_vs_native_bf16"] = merge(res["fused_vs_native_bf16"], stats(native_bf16, fused_bf16, target))
            res["native_bf16_vs_fp32"] = merge(res["native_bf16_vs_fp32"], stats(native_fp32, native_bf16, target))
            res["fused_vs_native_fp32"] = merge(res["fused_vs_native_fp32"], stats(native_fp32, fused_fp32, target))
        results.append({"length": length, **res})
    return {"task": task, "impl": impl, "checkpoint": str(checkpoint), "results": results}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--task", choices=("mqar", "selective_copy"), required=True)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--impl", choices=("fused_prep", "fused_strided"), default="fused_strided")
    parser.add_argument("--config", type=Path, default=Path("configs/synth/synth_v2.yaml"))
    parser.add_argument("--out", type=Path, help="write the JSON here instead of stdout")
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for the stock/fused Triton comparison")
    text = json.dumps(compare(args.task, args.checkpoint, args.impl, args.config), indent=1)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(text + "\n")
    else:
        print(text)


if __name__ == "__main__":
    main()
