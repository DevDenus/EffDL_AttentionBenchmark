"""Synthetic sequence tasks generated on the fly on the GPU. Each returns (inputs [B, L], labels [B, L]);
labels are -100 except at the positions that are scored.

mqar - multi-query associative recall (Zoology, Arora et al. 2023): P key-value pairs k1 v1 ... kP vP at the start,
       then Q queries (a key seen before) at random positions of the rest, the other positions are random filler
       tokens. At a query position the model must output that key's value. Keys / values / filler come from disjoint
       vocab ranges, so the answer can only come from recall.
selective_copy - selective copying (Mamba, Gu & Dao 2023): N data tokens at random positions among blank tokens,
       followed by N marker tokens; at the marker positions the model must output the data tokens in order.
Longer eval lengths keep P / Q / N fixed and only add filler / blanks (length generalisation).
"""
from __future__ import annotations

import torch


def mqar(B, L, vocab, num_kv_pairs, num_queries, device, gen):
    P, Q = num_kv_pairs, num_queries
    if 2 * P + Q > L:
        raise ValueError(f"mqar: 2*P + Q = {2 * P + Q} > L = {L}")
    n_key = (vocab - 1) // 3  # [1, 1+n_key) keys, then values, then filler
    k_lo, v_lo, f_lo = 1, 1 + n_key, 1 + 2 * n_key
    keys = torch.rand(B, n_key, device=device, generator=gen).argsort(-1)[:, :P] + k_lo  # distinct keys per row
    vals = torch.randint(v_lo, v_lo + n_key, (B, P), device=device, generator=gen)
    x = torch.randint(f_lo, vocab, (B, L), device=device, generator=gen)
    y = torch.full((B, L), -100, device=device, dtype=torch.long)
    x[:, 0:2 * P:2], x[:, 1:2 * P:2] = keys, vals
    # query positions: Q distinct positions in [2P, L); which pair each query asks about: uniform
    qpos = torch.rand(B, L - 2 * P, device=device, generator=gen).argsort(-1)[:, :Q] + 2 * P
    which = torch.randint(0, P, (B, Q), device=device, generator=gen)
    rows = torch.arange(B, device=device)[:, None]
    x[rows, qpos] = keys.gather(1, which)
    y[rows, qpos] = vals.gather(1, which)
    return x, y


def selective_copy(B, L, vocab_data, num_tokens, device, gen):
    N = num_tokens
    if 2 * N > L:
        raise ValueError(f"selective_copy: 2*N = {2 * N} > L = {L}")
    blank, marker, d_lo = 0, 1, 2
    data = torch.randint(d_lo, d_lo + vocab_data, (B, N), device=device, generator=gen)
    pos = torch.rand(B, L - N, device=device, generator=gen).argsort(-1)[:, :N].sort(-1).values  # in order
    x = torch.full((B, L), blank, device=device, dtype=torch.long)
    rows = torch.arange(B, device=device)[:, None]
    x[rows, pos] = data
    x[:, L - N:] = marker
    y = torch.full((B, L), -100, device=device, dtype=torch.long)
    y[:, L - N:] = data
    return x, y


TASKS = {"mqar": mqar, "selective_copy": selective_copy}


def vocab_size(task, t):
    return t["vocab"] if task == "mqar" else t["vocab_data"] + 2


def make_batch(task, t, B, L, device, gen):
    if task == "mqar":
        return mqar(B, L, t["vocab"], t["num_kv_pairs"], t["num_queries"], device, gen)
    return selective_copy(B, L, t["vocab_data"], t["num_tokens"], device, gen)
