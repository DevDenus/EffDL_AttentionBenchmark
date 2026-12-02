"""Run both GDN backends on the same weights and stored synthetic test protocol."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

import torch
import yaml

from synth.model import SynthLM
from synth.tasks import make_batch, vocab_size

from .adapter import ADAPTER


@torch.inference_mode()
def compare(checkpoint, task, cfg):
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for the native/Fused Triton A/B check")
    from . import kernel

    task_cfg = cfg["tasks"][task]
    train_cfg = cfg["train"]
    params = {"layer": ADAPTER, "d_model": 128, "heads": 4, "head_dim": 32, **cfg["model"]}
    dev = torch.device("cuda")
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True)
    if isinstance(weights, dict) and "state_dict" in weights:
        weights = weights["state_dict"]
    models = [
        SynthLM("gated_deltanet", impl, params, vocab_size(task, task_cfg), dev).eval()
        for impl in ("fla", "fused_prep")
    ]
    for model in models:
        model.load_state_dict(weights, strict=True)
    rng = torch.Generator(device=dev).manual_seed(cfg["seed"] + 2)
    rows = []
    for length in task_cfg["eval_lens"]:
        num_answers = native_correct = fused_correct = disagreements = 0
        max_logit_diff = 0.0
        for _ in range(train_cfg["eval_batches"]):
            x, y = make_batch(task, task_cfg, train_cfg["batch_size"], length, dev, rng)
            mask = y != -100
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=train_cfg["bf16"]):
                with patch.object(kernel, "fused_qk_beta", wraps=kernel.fused_qk_beta) as prep:
                    native = models[0](x)[mask]
                    if prep.call_count:
                        raise AssertionError("stock model unexpectedly called the experimental preparation")
                    fused = models[1](x)[mask]
                    if prep.call_count != params["n_layers"]:
                        raise AssertionError("experimental preparation must run in every GDN layer")
            torch.testing.assert_close(fused, native, rtol=2e-2, atol=2e-2)
            native_answer, fused_answer = native.argmax(-1), fused.argmax(-1)
            num_answers += native_answer.numel()
            native_correct += (native_answer == y[mask]).sum().item()
            fused_correct += (fused_answer == y[mask]).sum().item()
            disagreements += (native_answer != fused_answer).sum().item()
            max_logit_diff = max(max_logit_diff, (native.float() - fused.float()).abs().max().item())
        rows.append({
            "length": length,
            "answers": num_answers,
            "native_accuracy": native_correct / num_answers,
            "fused_accuracy": fused_correct / num_answers,
            "answer_disagreements": disagreements,
            "max_abs_logit_difference": max_logit_diff,
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--task", choices=("mqar", "selective_copy"), required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/synth/synth_v2.yaml"))
    args = parser.parse_args()
    cfg = yaml.safe_load(args.config.read_text())
    rows = compare(args.checkpoint, args.task, cfg)
    print(json.dumps({"task": args.task, "results": rows}, indent=2))
    if any(row["answer_disagreements"] for row in rows):
        raise SystemExit("native and fused predict different answers; inspect before marking quality parity")


if __name__ == "__main__":
    main()
