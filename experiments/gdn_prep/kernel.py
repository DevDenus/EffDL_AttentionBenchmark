"""Single-launch Q/K normalization and scalar beta activation for FLA Gated DeltaNet."""

import torch
import triton
import triton.language as tl


@triton.jit
def fused_qk_beta_kernel(
    Q, K, BETA_RAW, Q_OUT, K_OUT, BETA_OUT, Q_RSTD, K_RSTD, N_ROWS,
    D: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_ROWS: tl.constexpr, BETA_SCALE: tl.constexpr,
):
    rows = tl.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    cols = tl.arange(0, BLOCK_D)
    valid_rows = rows < N_ROWS
    valid = valid_rows[:, None] & (cols[None, :] < D)
    offsets = rows[:, None] * D + cols[None, :]

    q = tl.load(Q + offsets, mask=valid, other=0).to(tl.float32)
    k = tl.load(K + offsets, mask=valid, other=0).to(tl.float32)
    beta = tl.load(BETA_RAW + rows, mask=valid_rows, other=0).to(tl.float32)

    # Match fla.modules.norm.l2norm, including epsilon inside sqrt and FP32 reciprocal norms.
    q_rstd = 1.0 / tl.sqrt(tl.sum(q * q, axis=1) + 1e-6)
    k_rstd = 1.0 / tl.sqrt(tl.sum(k * k, axis=1) + 1e-6)
    tl.store(Q_OUT + offsets, q * q_rstd[:, None], mask=valid)
    tl.store(K_OUT + offsets, k * k_rstd[:, None], mask=valid)
    tl.store(Q_RSTD + rows, q_rstd, mask=valid_rows)
    tl.store(K_RSTD + rows, k_rstd, mask=valid_rows)
    tl.store(BETA_OUT + rows, BETA_SCALE * tl.sigmoid(beta), mask=valid_rows)


class _FusedQKBeta(torch.autograd.Function):
    @staticmethod
    def forward(ctx, q, k, beta_raw, beta_scale):
        q_out = torch.empty_like(q)
        k_out = torch.empty_like(k)
        beta_out = torch.empty_like(beta_raw, dtype=torch.float32)
        q_rstd = torch.empty_like(beta_out)
        k_rstd = torch.empty_like(beta_out)

        n_rows = beta_raw.numel()
        dim = q.shape[-1]
        block_dim = triton.next_power_of_2(dim)
        block_rows = min(16, max(1, 8192 // block_dim))
        with torch.cuda.device(q.device):
            fused_qk_beta_kernel[(triton.cdiv(n_rows, block_rows),)](
                q, k, beta_raw, q_out, k_out, beta_out, q_rstd, k_rstd, n_rows,
                D=dim, BLOCK_D=block_dim, BLOCK_ROWS=block_rows, BETA_SCALE=beta_scale,
                num_warps=4,
            )
        ctx.save_for_backward(q_out, q_rstd, k_out, k_rstd, beta_raw)
        ctx.beta_scale = beta_scale
        ctx.set_materialize_grads(False)
        return q_out, k_out, beta_out

    @staticmethod
    def backward(ctx, dq_out, dk_out, dbeta_out):
        from fla.modules.norm.l2norm import l2norm_bwd
        from fla.ops.common.gate import fused_beta_sigmoid_bwd

        q_out, q_rstd, k_out, k_rstd, beta_raw = ctx.saved_tensors
        dq = dk = dbeta = None
        with torch.cuda.device(q_out.device):
            if dq_out is not None and ctx.needs_input_grad[0]:
                dq = l2norm_bwd(q_out, q_rstd, dq_out.contiguous())
            if dk_out is not None and ctx.needs_input_grad[1]:
                dk = l2norm_bwd(k_out, k_rstd, dk_out.contiguous())
            if dbeta_out is not None and ctx.needs_input_grad[2]:
                dbeta = fused_beta_sigmoid_bwd(beta_raw, dbeta_out.contiguous(), scale=ctx.beta_scale)
        return dq, dk, dbeta, None


@triton.jit
def fused_qk_beta_strided_kernel(
    Q, K, BETA_RAW, Q_OUT, K_OUT, BETA_OUT, Q_RSTD, K_RSTD, N_ROWS, STRIDE_Q, STRIDE_K,
    H: tl.constexpr, D: tl.constexpr, BLOCK_D: tl.constexpr, BLOCK_ROWS: tl.constexpr, BETA_SCALE: tl.constexpr,
):
    """Same math as fused_qk_beta_kernel, but Q/K rows are read in place from a token-strided view.

    Row r = token * H + head. Inside a token the heads are packed (head stride D, element stride 1), tokens are
    STRIDE_Q / STRIDE_K elements apart. This is the layout of q/k sliced from FLA's fused short-convolution output
    [B, T, 3 * H * D], so the contiguous copies of Q and K are not needed. Outputs stay contiguous.
    """
    rows = tl.program_id(0).to(tl.int64) * BLOCK_ROWS + tl.arange(0, BLOCK_ROWS)
    cols = tl.arange(0, BLOCK_D)
    valid_rows = rows < N_ROWS
    valid = valid_rows[:, None] & (cols[None, :] < D)
    token, head = rows // H, rows % H
    q_in = (token * STRIDE_Q + head * D)[:, None] + cols[None, :]
    k_in = (token * STRIDE_K + head * D)[:, None] + cols[None, :]
    offsets = rows[:, None] * D + cols[None, :]

    q = tl.load(Q + q_in, mask=valid, other=0).to(tl.float32)
    k = tl.load(K + k_in, mask=valid, other=0).to(tl.float32)
    beta = tl.load(BETA_RAW + rows, mask=valid_rows, other=0).to(tl.float32)

    q_rstd = 1.0 / tl.sqrt(tl.sum(q * q, axis=1) + 1e-6)
    k_rstd = 1.0 / tl.sqrt(tl.sum(k * k, axis=1) + 1e-6)
    tl.store(Q_OUT + offsets, q * q_rstd[:, None], mask=valid)
    tl.store(K_OUT + offsets, k * k_rstd[:, None], mask=valid)
    tl.store(Q_RSTD + rows, q_rstd, mask=valid_rows)
    tl.store(K_RSTD + rows, k_rstd, mask=valid_rows)
    tl.store(BETA_OUT + rows, BETA_SCALE * tl.sigmoid(beta), mask=valid_rows)


# Launch overrides of the strided kernel for the tuning sweeps; None means the tuned table below.
STRIDED_CONFIG = {"block_rows": None, "num_warps": None}
# (rows per block, warps) by padded head width: the smallest worst-case slowdown over the swept shapes in three Nsight
# Compute runs with locked clocks (experiments/gdn_prep/tune_prep_ncu.py, RTX 4090,
# results/gdn_prep/rtx4090/v2/tune_prep_ncu_run*.json). Other widths use the original kernel's launch:
# min(16, 8192 // BLOCK_D) rows and 4 warps.
TUNED_LAUNCH = {32: (8, 1), 64: (4, 2), 128: (4, 1)}


def _launch(block_dim):
    rows, warps = TUNED_LAUNCH.get(block_dim, (min(16, max(1, 8192 // block_dim)), 4))
    return STRIDED_CONFIG["block_rows"] or rows, STRIDED_CONFIG["num_warps"] or warps


def _token_stride(x):
    """Elements between consecutive tokens if [B, T, H, D] can be read as packed heads of flat tokens, else None."""
    b, t, h, d = x.shape
    if x.stride(-1) != 1 or (h > 1 and x.stride(-2) != d):
        return None
    if b > 1 and t > 1 and x.stride(0) != t * x.stride(1):
        return None
    return x.stride(1) if t > 1 else (x.stride(0) if b > 1 else h * d)


class _FusedQKBetaStrided(_FusedQKBeta):
    @staticmethod
    def forward(ctx, q, k, beta_raw, beta_scale):
        b, t, h, d = q.shape
        q_out = torch.empty((b, t, h, d), device=q.device, dtype=q.dtype)
        k_out = torch.empty_like(q_out)
        beta_out = torch.empty_like(beta_raw, dtype=torch.float32)
        q_rstd = torch.empty_like(beta_out)
        k_rstd = torch.empty_like(beta_out)

        n_rows = beta_raw.numel()
        block_dim = triton.next_power_of_2(d)
        block_rows, num_warps = _launch(block_dim)
        with torch.cuda.device(q.device):
            fused_qk_beta_strided_kernel[(triton.cdiv(n_rows, block_rows),)](
                q, k, beta_raw, q_out, k_out, beta_out, q_rstd, k_rstd, n_rows, _token_stride(q), _token_stride(k),
                H=h, D=d, BLOCK_D=block_dim, BLOCK_ROWS=block_rows, BETA_SCALE=beta_scale,
                num_warps=num_warps,
            )
        ctx.save_for_backward(q_out, q_rstd, k_out, k_rstd, beta_raw)
        ctx.beta_scale = beta_scale
        ctx.set_materialize_grads(False)
        return q_out, k_out, beta_out


def _check_inputs(q, k, beta_raw):
    if q.ndim != 4 or q.shape != k.shape or beta_raw.shape != q.shape[:-1]:
        raise ValueError("expected Q/K [B, T, H, D] and scalar beta [B, T, H] with equal heads")
    if not q.is_cuda or q.device != k.device or q.device != beta_raw.device:
        raise ValueError("Q, K and beta must be on the same CUDA device")
    dtypes = (torch.float16, torch.bfloat16, torch.float32)
    if q.dtype != k.dtype or q.dtype not in dtypes or beta_raw.dtype not in dtypes:
        raise TypeError("expected FP16, BF16 or FP32 tensors, with matching Q/K dtypes")
    if not 0 < q.shape[-1] <= 65536 // q.element_size():
        raise ValueError("the head dimension must be positive and fit FLA's 64 KiB row limit")


def fused_qk_beta_strided(q, k, beta_raw, *, beta_scale=1.0):
    """fused_qk_beta that reads Q/K in place when their heads are packed (e.g. slices of a fused projection).

    Other layouts are copied to contiguous memory first. Outputs are contiguous, as in fused_qk_beta.
    """
    _check_inputs(q, k, beta_raw)
    if not beta_raw.numel():
        return q.contiguous(), k.contiguous(), float(beta_scale) * beta_raw.float().sigmoid()
    q = q if _token_stride(q) is not None else q.contiguous()
    k = k if _token_stride(k) is not None else k.contiguous()
    return _FusedQKBetaStrided.apply(q, k, beta_raw.contiguous(), float(beta_scale))


def fused_qk_beta(q, k, beta_raw, *, beta_scale=1.0):
    """Prepare contiguous [B, T, H, D] Q/K and [B, T, H] beta logits in one GPU launch.

    Normalized Q and K retain their input dtype. Activated beta and saved inverse norms
    are FP32, matching the chunk training path in Flash Linear Attention v0.6.0.
    """
    _check_inputs(q, k, beta_raw)
    if not (q.is_contiguous() and k.is_contiguous() and beta_raw.is_contiguous()):
        raise ValueError("Q, K and beta must be contiguous")
    if not beta_raw.numel():
        return q, k, float(beta_scale) * beta_raw.float().sigmoid()
    return _FusedQKBeta.apply(q, k, beta_raw, float(beta_scale))
