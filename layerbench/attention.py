"""Softmax-attention layers with switchable cores: full (MHA/GQA/MQA), sliding window, MLA.

The projections are the same for every implementation; only the attention core changes:
  eager - explicit matmul + masked softmax (materialises the T x T score matrix)
  sdpa  - torch.nn.functional.scaled_dot_product_attention (dispatcher picks flash / mem-efficient / math)
  flex  - torch FlexAttention with a block-sparse sliding-window mask (sliding window only)
  fa2   - flash-attn 2 (flash_attn_func for prefill, flash_attn_with_kvcache for decode)
Layouts: activations [B, T, d]; per-head tensors [B, T, H, D] (fa2) or [B, H, T, D] (eager / sdpa / flex).
"""
from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .base import LayerAdapter, Unsupported


def rope(x: Tensor, offset: int, theta: float = 10000.0) -> Tensor:
    """Rotary embedding on the last dim of x [B, T, H, D], positions offset..offset+T-1."""
    T, D = x.shape[1], x.shape[-1]
    inv = 1.0 / theta ** (torch.arange(0, D, 2, device=x.device, dtype=torch.float32) / D)
    f = torch.outer(torch.arange(offset, offset + T, device=x.device, dtype=torch.float32), inv)
    cos, sin = f.cos()[None, :, None, :].to(x.dtype), f.sin()[None, :, None, :].to(x.dtype)
    x1, x2 = x[..., ::2], x[..., 1::2]
    return torch.stack((x1 * cos - x2 * sin, x1 * sin + x2 * cos), dim=-1).flatten(-2)


def _fa2():
    try:
        import flash_attn
    except ImportError as e:  # noqa: F841
        raise Unsupported("flash-attn 2 is not installed")
    return flash_attn


_FLEX, _MASKS = None, {}


def _flex_attention():
    global _FLEX
    if _FLEX is None:
        from torch.nn.attention.flex_attention import flex_attention
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 256)
        _FLEX = torch.compile(flex_attention, dynamic=False)
    return _FLEX


def _window_mask(window, T, device):
    key = (window, T, str(device))
    if key not in _MASKS:
        from torch.nn.attention.flex_attention import create_block_mask
        with torch.inference_mode(False):  # a mask built under inference_mode could not be reused in training
            _MASKS[key] = create_block_mask(lambda b, h, q, kv: (q >= kv) & (q - kv < window), None, None, T, T,
                                            device=device)
    return _MASKS[key]


def eager_attention(q, k, v, scale, window=None, causal=True):
    """q [B, H, Tq, D], k/v [B, Hkv, Tk, D*] (GQA by grouping, no K/V copy); queries are the last Tq positions."""
    B, H, Tq, _ = q.shape
    Hkv, Tk = k.shape[1], k.shape[2]
    qg = q.reshape(B, Hkv, H // Hkv, Tq, -1)
    s = torch.matmul(qg, k.unsqueeze(2).transpose(-1, -2)).float() * scale  # [B, Hkv, G, Tq, Tk]
    if causal or window is not None:
        qpos = torch.arange(Tk - Tq, Tk, device=q.device)[:, None]
        kpos = torch.arange(Tk, device=q.device)[None, :]
        allowed = kpos <= qpos
        if window is not None:
            allowed = allowed & (qpos - kpos < window)
        s = s.masked_fill(~allowed, float("-inf"))
    p = s.softmax(-1).to(v.dtype)
    return torch.matmul(p, v.unsqueeze(2)).reshape(B, H, Tq, -1)


class SoftmaxAttention(nn.Module):
    def __init__(self, d, heads, kv_heads, head_dim, window=None):
        super().__init__()
        if heads % kv_heads:
            raise Unsupported(f"heads {heads} not divisible by kv_heads {kv_heads}")
        self.h, self.hkv, self.dh, self.window = heads, kv_heads, head_dim, window
        self.q_proj = nn.Linear(d, heads * head_dim, bias=False)
        self.k_proj = nn.Linear(d, kv_heads * head_dim, bias=False)
        self.v_proj = nn.Linear(d, kv_heads * head_dim, bias=False)
        self.o_proj = nn.Linear(heads * head_dim, d, bias=False)

    def qkv(self, x, offset):
        B, T, _ = x.shape
        q = rope(self.q_proj(x).view(B, T, self.h, self.dh), offset)
        k = rope(self.k_proj(x).view(B, T, self.hkv, self.dh), offset)
        v = self.v_proj(x).view(B, T, self.hkv, self.dh)
        return q, k, v


class AttentionAdapter(LayerAdapter):
    """Full attention (window=None) or sliding-window attention; MHA / GQA / MQA via kv_heads."""

    IMPLS = ("eager", "sdpa", "flex", "fa2")

    def __init__(self, p, impl, device, dtype):
        super().__init__(p, impl, device, dtype)
        self.window = p.get("window")
        if impl == "flex" and self.window is None:
            raise Unsupported("flex is used only for the sliding window (full attention uses sdpa / fa2)")
        if impl == "fa2":
            _fa2()
        kv = p.get("kv_heads") or p["heads"]
        self.module = SoftmaxAttention(p["d_model"], p["heads"], kv, p["head_dim"], self.window).to(device, dtype)
        self.scale = p["head_dim"] ** -0.5

    # -- core over full sequences (forward / prefill)
    def _attend(self, q, k, v):
        m, W = self.module, self.window
        if self.impl == "fa2":
            fa = _fa2()
            return fa.flash_attn_func(q, k, v, causal=True, window_size=(W - 1, 0) if W else (-1, -1))
        q, k, v = (t.transpose(1, 2) for t in (q, k, v))
        if self.impl == "eager":
            o = eager_attention(q, k, v, self.scale, W)
        elif self.impl == "sdpa":
            if W is None:
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True, enable_gqa=m.hkv != m.h)
            else:
                T = q.shape[2]
                i = torch.arange(T, device=q.device)
                mask = (i[None, :] <= i[:, None]) & (i[:, None] - i[None, :] < W)
                o = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=m.hkv != m.h)
        else:  # flex
            o = _flex_attention()(q, k, v, block_mask=_window_mask(W, q.shape[2], q.device),
                                  enable_gqa=m.hkv != m.h)
        return o.transpose(1, 2)

    def forward(self, x):
        B, T, _ = x.shape
        q, k, v = self.module.qkv(x, 0)
        return self.module.o_proj(self._attend(q, k, v).reshape(B, T, -1))

    def prefill(self, x, extra=0):
        B, T, _ = x.shape
        m = self.module
        q, k, v = m.qkv(x, 0)
        y = m.o_proj(self._attend(q, k, v).reshape(B, T, -1))
        cap = self.window if self.window else T + extra
        # cache layout [B, cap, Hkv, D]; sliding window = ring buffer of the last W keys (RoPE is already applied,
        # so the order inside the buffer does not matter for softmax)
        kc = k.new_zeros(B, cap, m.hkv, m.dh)
        vc = torch.zeros_like(kc)
        if self.window:
            n = min(T, cap)
            pos = torch.arange(T - n, T, device=x.device)
            kc[:, pos % cap], vc[:, pos % cap] = k[:, -n:], v[:, -n:]
        else:
            kc[:, :T], vc[:, :T] = k, v
        if self.impl != "fa2":  # eager / sdpa / flex read [B, Hkv, cap, D]
            kc, vc = kc.transpose(1, 2).contiguous(), vc.transpose(1, 2).contiguous()
        return y, {"k": kc, "v": vc, "pos": T}

    def decode(self, x, state):
        B = x.shape[0]
        m, W, pos = self.module, self.window, state["pos"]
        q, k, v = m.qkv(x, pos)
        kc, vc = state["k"], state["v"]
        cap = kc.shape[1] if self.impl == "fa2" else kc.shape[2]
        slot = pos % cap if W else pos
        if slot >= cap:
            raise RuntimeError("KV cache capacity exceeded")
        n = min(pos + 1, cap) if W else pos + 1
        if self.impl == "fa2":
            fa = _fa2()
            if W:  # write into the ring slot, then attend over the n valid entries
                kc[:, slot], vc[:, slot] = k[:, 0], v[:, 0]
                seqlens = torch.full((B,), n, dtype=torch.int32, device=x.device)
                o = fa.flash_attn_with_kvcache(q, kc, vc, cache_seqlens=seqlens, causal=False)
            else:  # append at pos and attend (in-place cache update inside the kernel)
                seqlens = torch.full((B,), pos, dtype=torch.int32, device=x.device)
                o = fa.flash_attn_with_kvcache(q, kc, vc, k=k, v=v, cache_seqlens=seqlens, causal=True)
            o = o.reshape(B, 1, -1)
        else:
            kc[:, :, slot], vc[:, :, slot] = k[:, 0], v[:, 0]
            qh = q.transpose(1, 2)
            ks, vs = kc[:, :, :n], vc[:, :, :n]
            if self.impl == "eager":
                o = eager_attention(qh, ks, vs, self.scale, causal=False)
            elif self.impl == "sdpa":
                o = F.scaled_dot_product_attention(qh, ks, vs, enable_gqa=m.hkv != m.h)
            else:  # flex: FlexDecoding over the whole ring buffer; the number of valid slots is a captured tensor
                # (masking via score_mod), so the shapes are constant and nothing recompiles while the cache fills
                valid = torch.tensor(n, device=x.device)
                o = _flex_attention()(qh, kc, vc, enable_gqa=m.hkv != m.h,
                                      score_mod=lambda sc, b, h, qi, kv: torch.where(kv < valid, sc, -float("inf")))
            o = o.transpose(1, 2).reshape(B, 1, -1)
        state["pos"] = pos + 1
        return m.o_proj(o), state

    def state_tensors(self, state):
        n = min(state["pos"], self.window) if self.window else state["pos"]
        if self.impl == "fa2":
            return [state["k"][:, :n], state["v"][:, :n]]
        return [state["k"][:, :, :n], state["v"][:, :, :n]]


class MLA(nn.Module):
    """Multi-head latent attention (DeepSeek-V2): KV compressed into c (kv_rank) + one shared RoPE key (rope_dim)."""

    def __init__(self, d, heads, head_dim, kv_rank, rope_dim):
        super().__init__()
        self.h, self.dn, self.dr, self.r = heads, head_dim, rope_dim, kv_rank
        self.q_proj = nn.Linear(d, heads * (head_dim + rope_dim), bias=False)
        self.kv_down = nn.Linear(d, kv_rank + rope_dim, bias=False)
        self.kv_norm = nn.RMSNorm(kv_rank)
        self.k_up = nn.Linear(kv_rank, heads * head_dim, bias=False)
        self.v_up = nn.Linear(kv_rank, heads * head_dim, bias=False)
        self.o_proj = nn.Linear(heads * head_dim, d, bias=False)

    def project(self, x, offset):
        B, T, _ = x.shape
        q = self.q_proj(x).view(B, T, self.h, self.dn + self.dr)
        q_nope, q_rope = q.split([self.dn, self.dr], -1)
        q_rope = rope(q_rope, offset)
        c, k_rope = self.kv_down(x).split([self.r, self.dr], -1)
        c = self.kv_norm(c)
        k_rope = rope(k_rope.unsqueeze(2), offset)  # [B, T, 1, R], shared by all heads
        return q_nope, q_rope, c, k_rope


class MLAAdapter(LayerAdapter):
    """Prefill/forward: decompress K, V and run the core. Decode: weight absorption (attention in latent space,
    MQA-like over the compressed cache [c, k_rope]); fa2 decode needs kv_rank + rope_dim <= 256."""

    IMPLS = ("eager", "sdpa", "fa2")

    def __init__(self, p, impl, device, dtype):
        super().__init__(p, impl, device, dtype)
        if impl == "fa2":
            _fa2()
        self.module = MLA(p["d_model"], p["heads"], p["head_dim"], p["kv_rank"], p["rope_dim"]).to(device, dtype)
        self.scale = (p["head_dim"] + p["rope_dim"]) ** -0.5

    def _full(self, x):
        m = self.module
        B, T, _ = x.shape
        q_nope, q_rope, c, k_rope = m.project(x, 0)
        q = torch.cat([q_nope, q_rope], -1)
        k = torch.cat([m.k_up(c).view(B, T, m.h, m.dn), k_rope.expand(-1, -1, m.h, -1)], -1)
        v = m.v_up(c).view(B, T, m.h, m.dn)
        if self.impl == "fa2":
            fa = _fa2()
            vp = F.pad(v, (0, m.dr))  # fa2 needs v head dim == qk head dim
            o = fa.flash_attn_func(q, k, vp, causal=True, softmax_scale=self.scale)[..., :m.dn]
        else:
            q, k, v = (t.transpose(1, 2) for t in (q, k, v))
            if self.impl == "eager":
                o = eager_attention(q, k, v, self.scale)
            else:
                o = F.scaled_dot_product_attention(q, k, v, is_causal=True, scale=self.scale)
            o = o.transpose(1, 2)
        return m.o_proj(o.reshape(B, T, -1)), c, k_rope

    def forward(self, x):
        return self._full(x)[0]

    def prefill(self, x, extra=0):
        y, c, k_rope = self._full(x)
        B, T, _ = x.shape
        m = self.module
        # [c | k_rope] per token, one "kv head"; in the activation dtype (under autocast the RMSNorm returns fp32 c,
        # k_rope comes from a Linear and has the compute dtype)
        cache = k_rope.new_zeros(B, T + extra, 1, m.r + m.dr)
        cache[:, :T, 0, :m.r], cache[:, :T, 0, m.r:] = c, k_rope[:, :, 0]
        return y, {"kv": cache, "pos": T}

    def decode(self, x, state):
        m, pos = self.module, state["pos"]
        B = x.shape[0]
        q_nope, q_rope, c, k_rope = m.project(x, pos)
        w_uk = m.k_up.weight.view(m.h, m.dn, m.r)
        q_lat = torch.einsum("bthd,hdr->bthr", q_nope, w_uk)
        q = torch.cat([q_lat, q_rope], -1)  # [B, 1, H, r + R]
        kv = state["kv"]
        new = torch.cat([c, k_rope[:, :, 0]], -1)
        if self.impl == "fa2":
            if m.r + m.dr > 256:
                raise Unsupported(f"fa2 head dim {m.r + m.dr} > 256 in absorbed MLA decode")
            fa = _fa2()
            seqlens = torch.full((B,), pos, dtype=torch.int32, device=x.device)
            # v = the same latent cache: softmax(.) @ [c | k_rope] -> its first r columns are softmax(.) @ c
            o = fa.flash_attn_with_kvcache(q, kv, kv, k=new.unsqueeze(2), v=new.unsqueeze(2), cache_seqlens=seqlens,
                                           softmax_scale=self.scale, causal=True)[..., :m.r]
        else:
            kv[:, pos, 0] = new[:, 0]
            lat = kv[:, :pos + 1].transpose(1, 2)  # [B, 1, n, r + R]
            qh = q.transpose(1, 2)
            if self.impl == "eager":
                o = eager_attention(qh, lat, lat[..., :m.r], self.scale, causal=False)
            else:
                o = F.scaled_dot_product_attention(qh, lat, lat[..., :m.r], scale=self.scale, enable_gqa=True)
            o = o.transpose(1, 2)
        w_uv = m.v_up.weight.view(m.h, m.dn, m.r)
        o = torch.einsum("bthr,hdr->bthd", o, w_uv).reshape(B, 1, -1)
        state["pos"] = pos + 1
        return m.o_proj(o), state

    def state_tensors(self, state):
        return [state["kv"][:, :state["pos"]]]
