"""Small causal LM for the synthetic tasks, built from the layer-benchmark adapters (same layer implementations).

    Embedding(V, d) -> n_layers x [x + Mixer(LN(x)); x + MLP(LN(x))] -> LN -> Linear(d, V)
No positional embedding outside the mixer (RoPE lives inside softmax attention / MLA / NSA).
"""
from __future__ import annotations

import torch
from torch import nn

from layerbench.base import make_adapter


class AdapterMixer(nn.Module):
    def __init__(self, adapter):
        super().__init__()
        self.adapter = adapter
        self.inner = adapter.module  # registers the parameters

    def forward(self, x):
        return self.adapter.forward(x)


class Block(nn.Module):
    def __init__(self, arch, impl, p, device):
        super().__init__()
        d = p["d_model"]
        self.norm1 = nn.LayerNorm(d)
        self.mixer = AdapterMixer(make_adapter(p.get("layer", arch), p, impl, device, torch.float32))
        self.norm2 = nn.LayerNorm(d)
        self.mlp = nn.Sequential(nn.Linear(d, p["mlp_ratio"] * d), nn.GELU(), nn.Linear(p["mlp_ratio"] * d, d))

    def forward(self, x):
        x = x + self.mixer(self.norm1(x))
        return x + self.mlp(self.norm2(x))


class SynthLM(nn.Module):
    def __init__(self, arch, impl, p, vocab, device):
        super().__init__()
        d = p["d_model"]
        self.embedding = nn.Embedding(vocab, d)
        nn.init.normal_(self.embedding.weight, std=0.02)
        self.blocks = nn.ModuleList(Block(arch, impl, p, device) for _ in range(p["n_layers"]))
        self.norm_f = nn.LayerNorm(d)
        self.head = nn.Linear(d, vocab, bias=False)
        if p.get("init", "default") == "gpt":
            self.apply(self._init_linear)
        self.to(device)

    @staticmethod
    def _init_linear(mod):
        """GPT / fla-model style init for every Linear of every arch (normal std 0.02, zero bias); arch-specific
        parameters (A_log, dt_bias, convs, norms) keep the layer's own init. Used with model.init: gpt."""
        if isinstance(mod, nn.Linear):
            nn.init.normal_(mod.weight, std=0.02)
            if mod.bias is not None:
                nn.init.zeros_(mod.bias)

    def forward(self, ids):
        x = self.embedding(ids)
        for b in self.blocks:
            x = b(x)
        return self.head(self.norm_f(x))

    def non_embedding_params(self):
        skip = {id(self.embedding.weight), id(self.head.weight)}
        return sum(q.numel() for q in self.parameters() if id(q) not in skip)

    @torch.inference_mode()
    def state_bytes(self, ids):
        """Decode state per sample after a prefill of ids (sum over layers), via each adapter's prefill."""
        total = 0
        x = self.embedding(ids)
        for b in self.blocks:
            h = b.norm1(x)
            _, st = b.mixer.adapter.prefill(h)
            total += sum(t.numel() * t.element_size() for t in b.mixer.adapter.state_tensors(st))
            x = b(x)
        return total / ids.shape[0]
