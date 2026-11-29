"""Classic nonlinear RNN layers with fused CUDA kernels:
  flashrnn - multihead LSTM (block-diagonal recurrence per head), NX-AI FlashRNN `cuda_fused` kernel;
  pararnn  - diagonal multihead GRU, Apple ParaRNN fused Newton forward + parallel adjoint backward.
`torch` = the sequential PyTorch recurrence of the same cell (reference; one step per token).

Both cells are ported from the 20 Newsgroups wrapper (rnnbench/models.py) without embedding / readout, plus an
output projection hidden -> d_model like attention's o_proj. Hidden size = heads * head_dim.
Decode = one step of the recurrence from the carried state (LSTM: h, c; GRU: h).
"""
from __future__ import annotations

import math
import os
import sys
from functools import lru_cache
from importlib.util import find_spec

import torch
from torch import Tensor, nn

from .base import LayerAdapter, Unsupported

_FLASH_DTYPES = {torch.float16: "float16", torch.bfloat16: "bfloat16", torch.float32: "float32"}


# --------------------------------------------------------------------------- FlashRNN LSTM

@lru_cache(maxsize=1)
def _flashrnn():
    # FlashRNN JIT-compiles its CUDA kernels on first use (torch cpp_extension): needs ninja (in the venv) and nvcc
    os.environ["PATH"] = os.path.dirname(sys.executable) + os.pathsep + os.environ.get("PATH", "")
    os.environ.setdefault("CUDA_HOME", "/usr/local/cuda-13.0")
    try:
        from flashrnn import flashrnn
    except ImportError as e:  # noqa: F841
        raise Unsupported("flashrnn is not installed")
    return flashrnn


class MultiheadLSTM(nn.Module):
    def __init__(self, d, heads, head_dim):
        super().__init__()
        self.h, self.dh, H = heads, head_dim, heads * head_dim
        self.in_proj = nn.Linear(d, 4 * H, bias=False)
        self.recurrent = nn.Parameter(torch.empty(4, heads, head_dim, head_dim))
        self.bias = nn.Parameter(torch.zeros(4, heads, head_dim))
        self.o_proj = nn.Linear(H, d, bias=False)
        nn.init.uniform_(self.recurrent, -1 / math.sqrt(head_dim), 1 / math.sqrt(head_dim))
        nn.init.xavier_uniform_(self.in_proj.weight)
        with torch.no_grad():
            self.bias[1].fill_(1.0)  # forget gate

    def gates(self, x):
        return self.in_proj(x).view(*x.shape[:-1], 4, self.h, self.dh)  # [B, T, 4, heads, hd]

    def fused(self, g, state=None):
        """FlashRNN cuda_fused over g [B, T, 4, heads, hd] -> (h [B, T, H], (h, c) each [B, heads, hd])."""
        init = torch.stack(state).unsqueeze(2) if state is not None else None
        with torch.cuda.device(g.device):
            traj, final = _flashrnn()(g, self.recurrent.to(g.dtype), self.bias.to(g.dtype), states=init,
                                      function="lstm", backend="cuda_fused", dtype=_FLASH_DTYPES[g.dtype])
        return traj[0].flatten(2), (final[0, :, 0], final[1, :, 0])

    def step(self, g, state):
        """Reference LSTM step: g [B, 4, heads, hd], state (h, c) [B, heads, hd]."""
        h, c = state
        rec = torch.einsum("bhi,ghij->bghj", h, self.recurrent.to(h.dtype).transpose(-1, -2))
        i, f, z, o = (g + rec + self.bias.to(g.dtype)).unbind(1)
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(z)
        return torch.sigmoid(o) * torch.tanh(c), c

    def loop(self, g, state=None):
        B = g.shape[0]
        if state is None:
            z = g.new_zeros(B, self.h, self.dh)
            state = (z, z)
        hs = []
        for t in range(g.shape[1]):
            state = self.step(g[:, t], state)
            hs.append(state[0])
        return torch.stack(hs, 1).flatten(2), state


class FlashRNNAdapter(LayerAdapter):
    IMPLS = ("torch", "flashrnn")

    def __init__(self, p, impl, device, dtype):
        super().__init__(p, impl, device, dtype)
        if impl == "flashrnn":
            _flashrnn()
        self.module = MultiheadLSTM(p["d_model"], p["heads"], p["head_dim"]).to(device, dtype)
        if impl == "flashrnn" and "batch_size" in p:
            # FlashRNN JIT-compiles (~30 s) one kernel per (hidden, batch, heads, dtype): build it here, not in the
            # timed loop (forward + backward kernels, compute dtype of the activations)
            act = torch.bfloat16 if dtype == torch.float32 else dtype
            with torch.autocast("cuda", dtype=torch.bfloat16, enabled=dtype == torch.float32):
                x = torch.zeros(p["batch_size"], 2, p["d_model"], device=device, dtype=act, requires_grad=True)
                self.forward(x).float().sum().backward()
            self.module.zero_grad(set_to_none=True)

    def _run(self, x, state=None):
        m = self.module
        g = m.gates(x)
        h, st = m.fused(g, state) if self.impl == "flashrnn" else m.loop(g, state)
        return m.o_proj(h.to(x.dtype)), st

    def forward(self, x):
        return self._run(x)[0]

    def prefill(self, x, extra=0):
        y, st = self._run(x)
        return y, tuple(t.contiguous() for t in st)

    def decode(self, x, state):
        m = self.module
        if self.impl == "flashrnn":
            y, st = self._run(x, state)
            return y, tuple(t.contiguous() for t in st)
        st = m.step(m.gates(x)[:, 0], state)
        return m.o_proj(st[0].flatten(1).to(x.dtype))[:, None], st

    def state_tensors(self, state):
        return list(state)


# --------------------------------------------------------------------------- ParaRNN diagonal GRU

@lru_cache(maxsize=1)
def _pararnn_ops():
    ops = torch.ops.parallel_reduce_cuda
    if not hasattr(ops, "fused_fwd_gru_diag_mh"):
        spec = find_spec("parallel_reduce_cuda")
        if spec is None:
            raise Unsupported("Apple ParaRNN extension (parallel_reduce_cuda) is not installed")
        torch.ops.load_library(spec.origin)
    return ops


def _gru_gates(gates, prev, rec):
    z, r, cand = gates.unbind(-1)
    a_z, a_r, a_c = rec.unbind(-1)
    update = torch.sigmoid(z + a_z * prev)
    reset = torch.sigmoid(r + a_r * prev)
    return update, reset, torch.tanh(cand + a_c * prev * reset)


def _gru_step(gates, prev, rec):
    u, _, p = _gru_gates(gates, prev, rec)
    return u * p + (1 - u) * prev


class _AppleParallelGRU(torch.autograd.Function):
    """Apple's fused Newton forward and parallel adjoint backward (fp32, layout [B, hidden, T, gate]); the local
    derivatives of every step are applied here with the chain rule."""

    @staticmethod
    def forward(ctx, rec, gates):
        ops = _pararnn_ops()
        with torch.cuda.device(gates.device):
            h = ops.fused_fwd_gru_diag_mh(rec, gates)
        ctx.save_for_backward(rec, gates, h)
        return h

    @staticmethod
    def backward(ctx, grad):
        rec, gates, h = ctx.saved_tensors
        ops = _pararnn_ops()
        with torch.cuda.device(gates.device):
            adj = ops.fused_bwd_gru_diag_mh(grad.contiguous(), h, rec, gates)
        prev = torch.cat((torch.zeros_like(h[..., :1]), h[..., :-1]), -1)
        u, r, p = _gru_gates(gates, prev, rec[None, :, None, :])
        g_u = adj * (p - prev) * u * (1 - u)
        g_p = adj * u * (1 - p.square())
        g_r = g_p * rec[None, :, None, 2] * prev * r * (1 - r)
        g_gates = torch.stack((g_u, g_r, g_p), -1)
        g_rec = torch.stack(((g_u * prev).sum((0, 2)), (g_r * prev).sum((0, 2)), (g_p * prev * r).sum((0, 2))), -1)
        return g_rec, g_gates


class DiagonalGRU(nn.Module):
    def __init__(self, d, heads, head_dim):
        super().__init__()
        if d != heads * head_dim:
            raise Unsupported(f"ParaRNN GRU projects each head's slice of x: needs d_model == heads * head_dim "
                              f"({d} != {heads}*{head_dim})")
        self.h, self.dh, H = heads, head_dim, heads * head_dim
        self.H = H
        self.in_weight = nn.Parameter(torch.empty(heads, head_dim, 3, head_dim))  # block-diagonal input projection
        self.recurrent = nn.Parameter(torch.empty(H, 3))  # diagonal recurrence
        self.bias = nn.Parameter(torch.zeros(H, 3))
        self.o_proj = nn.Linear(H, d, bias=False)
        lim = math.sqrt(6 / (head_dim + H))
        nn.init.uniform_(self.in_weight, -lim, lim)
        nn.init.normal_(self.recurrent, std=2 / math.sqrt(5 * H))
        with torch.no_grad():
            self.bias[:, 0].copy_(torch.linspace(0, -1, H))

    def gates(self, x):
        xh = x.view(*x.shape[:-1], self.h, self.dh)
        g = torch.einsum("...hi,higd->...hdg", xh, self.in_weight.to(x.dtype))
        return g.flatten(-3, -2) + self.bias.to(x.dtype)  # [B, T, H, 3]


class ParaRNNAdapter(LayerAdapter):
    IMPLS = ("torch", "pararnn")

    def __init__(self, p, impl, device, dtype):
        super().__init__(p, impl, device, dtype)
        if impl == "pararnn":
            _pararnn_ops()
        self.module = DiagonalGRU(p["d_model"], p["heads"], p["head_dim"]).to(device, dtype)

    def _seq(self, x):
        m = self.module
        g = m.gates(x)
        if self.impl == "pararnn":  # the fused solver works in fp32 (as the upstream adapter)
            packed = g.transpose(1, 2).contiguous().float()
            h = _AppleParallelGRU.apply(m.recurrent.float(), packed).transpose(1, 2)
            return h, h[:, -1].contiguous()
        st = g.new_zeros(g.shape[0], m.H)
        hs = []
        for t in range(g.shape[1]):
            st = _gru_step(g[:, t], st, m.recurrent.to(g.dtype))
            hs.append(st)
        return torch.stack(hs, 1), st

    def forward(self, x):
        h, _ = self._seq(x)
        return self.module.o_proj(h.to(x.dtype))

    def prefill(self, x, extra=0):
        h, st = self._seq(x)
        return self.module.o_proj(h.to(x.dtype)), st

    def decode(self, x, state):
        m = self.module
        g = m.gates(x)[:, 0]
        st = _gru_step(g.to(state.dtype), state, m.recurrent.to(state.dtype))  # fused solver has no stateful step
        return m.o_proj(st.to(x.dtype))[:, None], st

    def state_tensors(self, state):
        return [state]
