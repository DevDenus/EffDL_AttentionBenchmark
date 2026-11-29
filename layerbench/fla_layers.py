"""flash-linear-attention layers: NSA, Linear Attention, GLA, Gated DeltaNet, KDA, Mamba-2.

impl "fla"   - the layer as shipped: Triton chunk kernels for full sequences, fused_recurrent kernels for decode
               (Mamba-2: mamba_ssm SSD Triton kernels + causal-conv1d CUDA).
impl "torch" - the same layer object (same projections, short convs, norms, gates) with only the core
               sequence op swapped for fla's PyTorch reference (ops/*/naive.py; Mamba-2: fla's chunked torch path).
               The swap patches the layer module's globals, so it is process-wide: run one impl per process.
State = whatever the layer stores in its FLACache (recurrent state, conv states, KV for NSA).
"""
from __future__ import annotations

import torch
import torch.nn.functional as F

from .base import LayerAdapter, Unsupported


def tensors_of(obj):
    if isinstance(obj, torch.Tensor):
        return [obj]
    if isinstance(obj, dict):
        obj = list(obj.values())
    if isinstance(obj, (list, tuple)):
        return [t for o in obj for t in tensors_of(o)]
    return []


def _vfirst(s, flag):
    return s.transpose(-1, -2).contiguous() if (s is not None and flag) else s


# --------------------------------------------------------------------------- PyTorch-reference wrappers

def _patch_linear_attn():
    import fla.layers.linear_attn as M
    from fla.ops.linear_attn.naive import naive_chunk_linear_attn, naive_recurrent_linear_attn

    def chunk(q, k, v, initial_state=None, output_final_state=False, normalize=False, cu_seqlens=None, **_):
        if initial_state is not None or q.shape[1] % 64:
            return naive_recurrent_linear_attn(q, k, v, initial_state=initial_state,
                                               output_final_state=output_final_state, normalize=normalize)
        o = naive_chunk_linear_attn(q, k, v, normalize=normalize)
        s = torch.einsum("bthk,bthv->bhkv", k.float(), v.float()) if output_final_state else None
        return o, s

    def recurrent(q, k, v, initial_state=None, output_final_state=False, normalize=False, cu_seqlens=None, **_):
        return naive_recurrent_linear_attn(q, k, v, initial_state=initial_state,
                                           output_final_state=output_final_state, normalize=normalize)

    M.chunk_linear_attn = M.fused_chunk_linear_attn = chunk
    M.fused_recurrent_linear_attn = recurrent


def _patch_gla():
    import fla.layers.gla as M
    from fla.ops.gla.naive import naive_recurrent_gla  # fla has no chunked torch GLA reference

    def run(q, k, v, g=None, gk=None, initial_state=None, output_final_state=False, state_v_first=False,
            cu_seqlens=None, **_):
        o, s = naive_recurrent_gla(q, k, v, g if g is not None else gk, initial_state=_vfirst(initial_state, state_v_first),
                                   output_final_state=output_final_state)
        return o, _vfirst(s, state_v_first)

    M.chunk_gla = M.fused_chunk_gla = M.fused_recurrent_gla = run


def _delta_prep(q, k, beta, use_qk_l2norm_in_kernel, use_beta_sigmoid_in_kernel, allow_neg_eigval):
    if use_qk_l2norm_in_kernel:
        q, k = F.normalize(q.float(), dim=-1), F.normalize(k.float(), dim=-1)
    if use_beta_sigmoid_in_kernel:
        beta = beta.float().sigmoid() * (2.0 if allow_neg_eigval else 1.0)
    return q, k, beta


def _patch_gated_deltanet():
    import fla.layers.gated_deltanet as M
    from fla.ops.gated_delta_rule.gate import naive_gdn_gate
    from fla.ops.gated_delta_rule.naive import naive_chunk_gated_delta_rule, naive_recurrent_gated_delta_rule

    def make(chunked):
        def run(q, k, v, g, beta, initial_state=None, output_final_state=False, use_qk_l2norm_in_kernel=False,
                use_beta_sigmoid_in_kernel=False, allow_neg_eigval=False, state_v_first=False, cu_seqlens=None,
                use_gate_in_kernel=False, A_log=None, dt_bias=None, **_):
            q, k, beta = _delta_prep(q, k, beta, use_qk_l2norm_in_kernel, use_beta_sigmoid_in_kernel, allow_neg_eigval)
            if use_gate_in_kernel:
                g = naive_gdn_gate(g, A_log, dt_bias)
            h0 = _vfirst(initial_state, state_v_first)
            if chunked and q.shape[1] > 1:
                o, s = naive_chunk_gated_delta_rule(q, k, v, g.float(), beta, initial_state=h0,
                                                    output_final_state=output_final_state)
            else:
                o, s = naive_recurrent_gated_delta_rule(q, k, v, beta, g.float(), initial_state=h0,
                                                        output_final_state=output_final_state)
            return o.to(v.dtype), _vfirst(s, state_v_first)
        return run

    M.chunk_gated_delta_rule = make(True)
    M.fused_recurrent_gated_delta_rule = make(False)


def _patch_kda():
    import fla.layers.kda as M
    from fla.ops.kda.gate import naive_kda_gate
    from fla.ops.kda.naive import naive_chunk_kda, naive_recurrent_kda

    def make(chunked):
        def run(q, k, v, g, beta, A_log=None, dt_bias=None, initial_state=None, output_final_state=False,
                use_qk_l2norm_in_kernel=False, use_gate_in_kernel=False, use_beta_sigmoid_in_kernel=False,
                allow_neg_eigval=False, lower_bound=None, state_v_first=False, cu_seqlens=None, **_):
            if lower_bound is not None:
                raise Unsupported("torch KDA reference: lower_bound gate is not wrapped")
            q, k, beta = _delta_prep(q, k, beta, use_qk_l2norm_in_kernel, use_beta_sigmoid_in_kernel, allow_neg_eigval)
            if use_gate_in_kernel:
                g = naive_kda_gate(g, A_log, dt_bias)
            h0 = _vfirst(initial_state, state_v_first)
            T = q.shape[1]
            # fla's naive_chunk_kda backward gives non-finite grads (exp of cumulative gates before masking), so
            # under autograd the recurrent reference is used (slower, but exact gradients)
            training = torch.is_grad_enabled() and any(t.requires_grad for t in (q, k, v, g))
            if chunked and T > 1 and not training:
                # naive_chunk_kda needs T % 64 == 0: pad with k = 0, beta = 0, g = 0 (log-decay 0), which leaves the
                # state unchanged, and drop the padded outputs
                pad = (-T) % 64
                if pad:
                    q, k, v, g = (F.pad(t, (0, 0, 0, 0, 0, pad)) for t in (q, k, v, g))
                    beta = F.pad(beta, (0, 0, 0, pad))
                o, s = naive_chunk_kda(q, k, v, g.float(), beta, initial_state=h0, output_final_state=output_final_state)
                o = o[:, :T]
            else:
                o, s = naive_recurrent_kda(q, k, v, g.float(), beta, initial_state=h0, output_final_state=output_final_state)
            return o.to(v.dtype), _vfirst(s, state_v_first)
        return run

    M.chunk_kda = make(True)
    M.fused_recurrent_kda = make(False)


def _patch_mamba2():
    import fla.layers.mamba2 as M
    M.is_fast_path_available = False  # -> Mamba2.torch_forward (chunked SSD in PyTorch)


def _patch_nsa():
    import fla.layers.nsa as M
    from fla.ops.nsa.naive import naive_nsa
    def run(q, k, v, g_cmp=None, g_slc=None, g_swa=None, **kw):
        TQ, T = q.shape[1], k.shape[1]
        if TQ == T:
            return naive_nsa(q, k, v, g_cmp, g_slc, g_swa, **kw)
        # decode (TQ < T): naive_nsa assumes queries at positions 0..TQ-1; left-pad the queries to T (each query is
        # computed independently and causally) and keep the last TQ outputs
        pad = T - TQ
        q, g_cmp, g_slc, g_swa = (None if t is None else F.pad(t, (0, 0) * (t.ndim - 2) + (pad, 0))
                                  for t in (q, g_cmp, g_slc, g_swa))
        return naive_nsa(q, k, v, g_cmp, g_slc, g_swa, **kw)[:, pad:]

    M.parallel_nsa = run


# --------------------------------------------------------------------------- adapters

class FLAAdapter(LayerAdapter):
    IMPLS = ("torch", "fla")
    PATCH = None
    _patched = False

    @classmethod
    def prepare(cls, impl):
        if impl == "torch" and not FLAAdapter._patched:
            cls.PATCH()
            FLAAdapter._patched = True

    def __init__(self, p, impl, device, dtype):
        super().__init__(p, impl, device, dtype)
        self.module = self.build(p).to(device, dtype)

    def build(self, p):
        raise NotImplementedError

    def forward(self, x):
        return self.module(x)[0]

    def prefill(self, x, extra=0):
        from fla.models.utils import FLACache
        cache = FLACache()
        y = self.module(x, past_key_values=cache, use_cache=True)[0]
        return y, cache

    def decode(self, x, state):
        y = self.module(x, past_key_values=state, use_cache=True)[0]
        return y, state

    def state_tensors(self, state):
        return tensors_of(state[0])


class NSAAdapter(FLAAdapter):
    PATCH = staticmethod(_patch_nsa)

    def build(self, p):
        from fla.layers import NativeSparseAttention
        kv = p.get("kv_heads") or max(1, p["heads"] // 16)
        if p["heads"] % kv or (p["heads"] // kv) % 16:
            raise Unsupported(f"NSA kernels need heads / kv_heads to be a multiple of 16 (heads {p['heads']}, kv {kv})")
        return NativeSparseAttention(hidden_size=p["d_model"], num_heads=p["heads"], num_kv_heads=kv,
                                     head_dim=p["head_dim"], block_size=p["block_size"],
                                     block_counts=p["block_counts"], window_size=p["window"], layer_idx=0)


class LinearAttentionAdapter(FLAAdapter):
    PATCH = staticmethod(_patch_linear_attn)

    def build(self, p):
        from fla.layers import LinearAttention
        return LinearAttention(mode="chunk", hidden_size=p["d_model"], num_heads=p["heads"],
                               expand_k=p["heads"] * p["head_dim"] / p["d_model"],
                               expand_v=p["heads"] * p["head_dim"] / p["d_model"],
                               feature_map=p.get("feature_map", "elu"), layer_idx=0)


class GLAAdapter(FLAAdapter):
    PATCH = staticmethod(_patch_gla)

    def build(self, p):
        from fla.layers import GatedLinearAttention
        e = p["heads"] * p["head_dim"] / p["d_model"]
        return GatedLinearAttention(mode="chunk", hidden_size=p["d_model"], num_heads=p["heads"],
                                    expand_k=p.get("expand_k", 1.0) * e, expand_v=e,
                                    use_short_conv=p.get("short_conv", False), layer_idx=0)


class GatedDeltaNetAdapter(FLAAdapter):
    PATCH = staticmethod(_patch_gated_deltanet)

    def build(self, p):
        from fla.layers import GatedDeltaNet
        return GatedDeltaNet(mode="chunk", hidden_size=p["d_model"], num_heads=p["heads"], head_dim=p["head_dim"],
                             expand_v=1, use_short_conv=True, layer_idx=0)


class KDAAdapter(FLAAdapter):
    PATCH = staticmethod(_patch_kda)

    def build(self, p):
        from fla.layers import KimiDeltaAttention
        return KimiDeltaAttention(mode="chunk", hidden_size=p["d_model"], num_heads=p["heads"],
                                  head_dim=p["head_dim"], expand_v=1, layer_idx=0)


class Mamba2Adapter(FLAAdapter):
    PATCH = staticmethod(_patch_mamba2)

    def build(self, p):
        import fla.layers.mamba2 as M
        if self.impl == "fla" and not M.is_fast_path_available:
            raise Unsupported("mamba_ssm Triton kernels are not importable")
        return M.Mamba2(hidden_size=p["d_model"], head_dim=p["head_dim"], expand=p.get("expand", 2),
                        state_size=p["state_size"], n_groups=p.get("n_groups", 1), layer_idx=0)
