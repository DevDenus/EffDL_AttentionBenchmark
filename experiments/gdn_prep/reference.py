"""Portable Gated DeltaNet formulas and deterministic CPU FP64 checks.

Run with python -m experiments.gdn_prep.reference. Requires only PyTorch.
"""

from __future__ import annotations

import math
import os

import torch
from torch import Tensor
from torch.nn.functional import softplus


def _float_math(tensor: Tensor) -> Tensor:
    return tensor if tensor.dtype == torch.float64 else tensor.float()


def _normalize(tensor: Tensor, eps: float) -> Tensor:
    values = _float_math(tensor)
    inverse_norm = (values.square().sum(dim=-1, keepdim=True) + eps).rsqrt()
    return (values * inverse_norm).to(tensor.dtype)


def prepare(
    q: Tensor,
    k: Tensor,
    beta_raw: Tensor,
    g_raw: Tensor,
    a_log: Tensor,
    dt_bias: Tensor | None = None,
    *,
    eps: float = 1e-6,
    beta_scale: float = 1.0,
) -> tuple[Tensor, Tensor, Tensor, Tensor]:
    """Normalize Q/K, activate beta, and compute a natural-log decay per head."""
    g = _float_math(g_raw)
    if dt_bias is not None:
        g = g + dt_bias.to(g.dtype)
    g = -a_log.to(g.dtype).exp() * softplus(g)
    beta = _float_math(beta_raw).sigmoid() * beta_scale
    return _normalize(q, eps), _normalize(k, eps), beta, g


def _initial_state(k: Tensor, v: Tensor, h0: Tensor | None) -> Tensor:
    if h0 is not None:
        return h0
    return k.new_zeros(k.shape[0], k.shape[2], k.shape[3], v.shape[3])


def sequential_gdn(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    beta: Tensor,
    g: Tensor,
    h0: Tensor | None = None,
    scale: float | None = None,
) -> tuple[Tensor, Tensor]:
    """Evaluate the token recurrence directly for inputs [batch, time, head, dim].

    Beta and natural-log decay g have shape [batch, time, head]. State has
    shape [batch, head, key_dim, value_dim].
    """
    scale = q.size(-1) ** -0.5 if scale is None else scale
    state = _initial_state(k, v, h0)
    outputs = []
    for query, key, value, write, decay in zip(
        q.unbind(1), k.unbind(1), v.unbind(1), beta.unbind(1), g.unbind(1)
    ):
        state = state * decay.exp()[..., None, None]
        residual = value - (key.unsqueeze(-1) * state).sum(dim=-2)
        update = write.unsqueeze(-1) * residual
        state = state + key.unsqueeze(-1) * update.unsqueeze(-2)
        outputs.append((query.unsqueeze(-1) * state).sum(dim=-2) * scale)
    return torch.stack(outputs, dim=1), state


def chunk_gdn(
    q: Tensor,
    k: Tensor,
    v: Tensor,
    beta: Tensor,
    g: Tensor,
    h0: Tensor | None = None,
    scale: float | None = None,
    *,
    chunk_size: int = 64,
) -> tuple[Tensor, Tensor]:
    """Independently solve the unit lower triangular update system per chunk."""
    if chunk_size < 1:
        raise ValueError("chunk_size must be positive")
    scale = q.size(-1) ** -0.5 if scale is None else scale
    state = _initial_state(k, v, h0)
    inputs = (tensor.transpose(1, 2).split(chunk_size, dim=2) for tensor in (q, k, v, beta, g))
    outputs = []
    for query, key, value, write, decay in zip(*inputs):
        cum_log = decay.cumsum(dim=-1)
        time = torch.arange(key.size(-2), device=key.device)
        causal = time[:, None] >= time[None, :]
        strict = time[:, None] > time[None, :]
        log_decay = cum_log.unsqueeze(-1) - cum_log.unsqueeze(-2)
        # Discard future log-decays before the exponential to avoid overflows.
        pair_decay = log_decay.masked_fill(~causal, 0).exp().masked_fill(~causal, 0)
        start_decay = cum_log.exp().unsqueeze(-1)
        key_gram = key @ key.transpose(-1, -2)
        lower = (write.unsqueeze(-1) * pair_decay * key_gram).masked_fill(~strict, 0)
        rhs = write.unsqueeze(-1) * (value - start_decay * (key @ state))
        updates = torch.linalg.solve_triangular(lower, rhs, upper=False, unitriangular=True)
        query_gram = query @ key.transpose(-1, -2)
        outputs.append(scale * (start_decay * (query @ state) + (query_gram * pair_decay) @ updates))
        last_decay = pair_decay[..., -1, :].unsqueeze(-1)
        state = start_decay[..., -1:, :] * state + key.transpose(-1, -2) @ (last_decay * updates)
    return torch.cat(outputs, dim=2).transpose(1, 2), state


def _case(length: int, overwrite: bool) -> tuple[Tensor, ...]:
    rng = torch.Generator(device="cpu").manual_seed(9201 + 11 * length + int(overwrite))

    def normal(*shape: int) -> Tensor:
        return torch.randn(*shape, generator=rng, dtype=torch.float64)

    batch, heads, key_dim, value_dim = 2, 2, 5, 3
    shape = batch, length, heads
    q = normal(*shape, key_dim)
    k = normal(*shape, key_dim)
    v = normal(*shape, value_dim)
    beta_raw = normal(*shape) * 0.8
    g_raw = normal(*shape) * 0.7 - 0.5
    if overwrite:
        # Repeated keys stress in-place replacement and the chunk state handoff.
        k = k * 0.03
        k[..., 0] += 1.5
        beta_raw += 3.0
        g_raw -= 3.0
    a_log = normal(heads) * 0.2 - 1.4
    dt_bias = normal(heads) * 0.1
    h0 = normal(batch, heads, key_dim, value_dim) * 0.4
    return tuple(value.requires_grad_() for value in (q, k, v, beta_raw, g_raw, a_log, dt_bias, h0))


def _prepared_forward(rule, args: tuple[Tensor, ...]) -> tuple[Tensor, Tensor]:
    q, k, v, beta_raw, g_raw, a_log, dt_bias, h0 = args
    q, k, beta, g = prepare(q, k, beta_raw, g_raw, a_log, dt_bias)
    return rule(q, k, v, beta, g, h0)


def _assert_close(actual: Tensor, expected: Tensor) -> float:
    torch.testing.assert_close(actual, expected, rtol=2e-10, atol=2e-11)
    return (actual - expected).detach().abs().max().item()


def _test_forward_backward() -> tuple[float, float]:
    max_value_error, max_gradient_error = 0.0, 0.0
    for overwrite in (False, True):
        for length in (63, 64, 65, 127, 128, 129):
            args = _case(length, overwrite)
            seq_outputs = _prepared_forward(sequential_gdn, args)
            chunk_outputs = _prepared_forward(chunk_gdn, args)
            rng = torch.Generator(device="cpu").manual_seed(145 + length)
            weights = tuple(torch.randn(t.shape, generator=rng, dtype=t.dtype) for t in seq_outputs)
            for actual, expected in zip(chunk_outputs, seq_outputs):
                max_value_error = max(max_value_error, _assert_close(actual, expected))
            expected_grads = torch.autograd.grad(seq_outputs, args, grad_outputs=weights)
            actual_grads = torch.autograd.grad(chunk_outputs, args, grad_outputs=weights)
            for actual, expected in zip(actual_grads, expected_grads):
                assert actual.isfinite().all() and actual.abs().max().item() > 0
                max_gradient_error = max(max_gradient_error, _assert_close(actual, expected))
    return max_value_error, max_gradient_error


def _test_prepare() -> None:
    q = torch.tensor([[[[0.0, 0.0], [3.0, 4.0]], [[0.0001, 0.0002], [4.0, -3.0]]]], dtype=torch.float64)
    beta_raw = torch.tensor([[[0.0, 2.0], [-4.0, 3.0]]], dtype=torch.float64)
    g_raw = torch.tensor([[[-100.0, 100.0], [0.0, -3.0]]], dtype=torch.float64)
    a_log = torch.tensor([-1.0, 2.0], dtype=torch.float64)
    dt_bias = torch.tensor([0.3, -0.2], dtype=torch.float64)
    query, key, beta, gate = prepare(q, -q, beta_raw, g_raw, a_log, dt_bias, beta_scale=2)
    for t in range(q.shape[1]):
        for h in range(q.shape[2]):
            row = q[0, t, h].tolist()
            norm = math.sqrt(sum(x * x for x in row) + 1e-6)
            normalized = q.new_tensor([x / norm for x in row])
            _assert_close(query[0, t, h], normalized)
            _assert_close(key[0, t, h], -normalized)
            expected_beta = 2 / (1 + math.exp(-beta_raw[0, t, h].item()))
            _assert_close(beta[0, t, h], beta.new_tensor(expected_beta))
            gate_input = (g_raw[0, t, h] + dt_bias[h]).item()
            expected_gate = -math.exp(a_log[h].item()) * math.log1p(math.exp(gate_input))
            _assert_close(gate[0, t, h], gate.new_tensor(expected_gate))

    q, k, beta, gate = prepare(q.bfloat16(), q.bfloat16(), beta_raw.bfloat16(), g_raw.bfloat16(),
                               a_log.float(), None)
    assert q.dtype == k.dtype == torch.bfloat16
    assert beta.dtype == gate.dtype == torch.float32


def _test_causality_and_overwrite() -> None:
    length, cut = 129, 65
    args = _case(length, overwrite=False)
    output, _ = _prepared_forward(chunk_gdn, args)
    prefix_args = tuple(value[:, :cut] if index < 5 else value for index, value in enumerate(args))
    prefix_output, _ = _prepared_forward(chunk_gdn, prefix_args)
    _assert_close(output[:, :cut], prefix_output)
    for gradient in torch.autograd.grad(output[:, :cut].sum(), args[:5]):
        assert torch.count_nonzero(gradient[:, cut:]).item() == 0

    # Each write to an identical unit key replaces that component completely.
    key = torch.zeros((1, 129, 1, 2), dtype=torch.float64)
    key[..., 0] = 1
    values = torch.arange(129, dtype=torch.float64).view(1, 129, 1, 1)
    beta = torch.ones((1, 129, 1), dtype=torch.float64)
    h0 = torch.tensor([[[[17.0], [23.0]]]], dtype=torch.float64)
    expected_final = torch.tensor([[[[128.0], [23.0]]]], dtype=torch.float64)
    for rule in (sequential_gdn, chunk_gdn):
        output, final = rule(key, key, values, beta, torch.zeros_like(beta), h0, scale=1)
        _assert_close(output, values)
        _assert_close(final, expected_final)

    # Decay the whole state first, then replace one component fractionally.
    h0 = key.new_tensor([[[[4.0], [6.0]]]])
    for rule in (sequential_gdn, chunk_gdn):
        output, final = rule(
            key[:, :1].flip(-1), key[:, :1], values.new_full((1, 1, 1, 1), 10),
            beta[:, :1] * 0.25, beta[:, :1] * math.log(0.5), h0, scale=1,
        )
        _assert_close(output, output.new_full((1, 1, 1, 1), 3))
        _assert_close(final, key.new_tensor([[[[4.0], [3.0]]]]))


def _test_triton_interpreter() -> None:
    import triton

    from .kernel import fused_qk_beta_kernel

    rng = torch.Generator(device="cpu").manual_seed(7)
    rows = 65
    for dim in (32, 33, 64):
        q = torch.randn((rows, dim), generator=rng)
        k = torch.randn((rows, dim), generator=rng)
        beta = torch.randn((rows,), generator=rng)
        q[0] = 0
        k[-1] *= 1e-4
        beta[0], beta[-1] = -20, 20
        q_out, k_out = torch.empty_like(q), torch.empty_like(k)
        b_out, q_rstd, k_rstd = (torch.empty_like(beta) for _ in range(3))
        fused_qk_beta_kernel[(triton.cdiv(rows, 16),)](
            q, k, beta, q_out, k_out, b_out, q_rstd, k_rstd, rows,
            D=dim, BLOCK_D=triton.next_power_of_2(dim), BLOCK_ROWS=16, BETA_SCALE=2.0, num_warps=4,
        )
        for inp, out, rstd in ((q, q_out, q_rstd), (k, k_out, k_rstd)):
            expected_rstd = (inp.square().sum(-1) + 1e-6).rsqrt()
            torch.testing.assert_close(rstd, expected_rstd, rtol=2e-6, atol=1e-6)
            torch.testing.assert_close(out, inp * expected_rstd[:, None], rtol=2e-6, atol=1e-6)
        torch.testing.assert_close(b_out, 2 * beta.sigmoid(), rtol=2e-6, atol=1e-6)
    print("Triton CPU interpreter: FP32 outputs, inverse norms, and masked tails passed.")


def main() -> None:
    torch.set_num_threads(1)
    _test_prepare()
    forward_error, gradient_error = _test_forward_backward()
    _test_causality_and_overwrite()
    print("GDN FP64 CPU: 12 chunk-boundary cases passed, plus prep, causality and exact overwrite.")
    print(f"Maximum absolute error: outputs/state {forward_error:.2e}, gradients {gradient_error:.2e}.")
    if os.environ.get("TRITON_INTERPRET") == "1":
        _test_triton_interpreter()


if __name__ == "__main__":
    main()
