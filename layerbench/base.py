"""Layer-adapter contract of the layer benchmark (model-agnostic: any class implementing it can be benchmarked).

An adapter wraps one randomly initialised sequence-mixing layer [B, T, d] -> [B, T, d] in one implementation:
    __init__(params: dict, impl: str, device, dtype)    params = resolved sweep point (d_model, heads, head_dim, ...)
    module: nn.Module                                   parameters / buffers (for train mode and weight size)
    forward(x) -> y                                     full causal sequence, no state
    prefill(x, extra) -> (y, state)                     same + the state needed to decode; `extra` = number of tokens
                                                        that will be decoded afterwards (to preallocate caches)
    decode(x_t [B, 1, d], state) -> (y_t, state)        one generation step
    state_tensors(state) -> list[Tensor]                what must be kept between decode steps (counted in bytes)
Raise `Unsupported` (constructor or method) for a combination the implementation cannot run; it is recorded as such.
Register new adapters in REGISTRY below or reference them from the config as "module.path:ClassName".
"""
from __future__ import annotations

import importlib


class Unsupported(Exception):
    """The implementation cannot run this configuration (recorded as status 'unsupported', not as an error)."""


class LayerAdapter:
    IMPLS: tuple = ()

    def __init__(self, p, impl, device, dtype):
        if self.IMPLS and impl not in self.IMPLS:
            raise Unsupported(f"{type(self).__name__} has no implementation {impl!r} (has {self.IMPLS})")
        self.p, self.impl, self.device, self.dtype = p, impl, device, dtype

    def forward(self, x):
        raise NotImplementedError

    def prefill(self, x, extra=0):
        raise NotImplementedError

    def decode(self, x, state):
        raise NotImplementedError

    def state_tensors(self, state):
        raise NotImplementedError


REGISTRY = {
    "full_attn": "layerbench.attention:AttentionAdapter",
    "swa": "layerbench.attention:AttentionAdapter",
    "mla": "layerbench.attention:MLAAdapter",
    "nsa": "layerbench.fla_layers:NSAAdapter",
    "linear_attn": "layerbench.fla_layers:LinearAttentionAdapter",
    "gla": "layerbench.fla_layers:GLAAdapter",
    "gated_deltanet": "layerbench.fla_layers:GatedDeltaNetAdapter",
    "kda": "layerbench.fla_layers:KDAAdapter",
    "mamba2": "layerbench.fla_layers:Mamba2Adapter",
    "flashrnn": "layerbench.rnn_layers:FlashRNNAdapter",
    "pararnn": "layerbench.rnn_layers:ParaRNNAdapter",
}


def adapter_class(arch):
    target = REGISTRY.get(arch, arch)
    if ":" not in target:
        raise ValueError(f"unknown arch {arch!r}: not in REGISTRY and not 'module:Class'")
    mod, cls = target.split(":")
    return getattr(importlib.import_module(mod), cls)


def make_adapter(arch, params, impl, device, dtype):
    cls = adapter_class(arch)
    if hasattr(cls, "prepare"):
        cls.prepare(impl)  # process-wide setup (e.g. swapping fla kernels for the PyTorch references)
    return cls(params, impl, device, dtype)
