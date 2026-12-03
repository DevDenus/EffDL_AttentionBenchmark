"""Compare preparation, training gradients, and cached GDN outputs on CUDA."""

from unittest.mock import patch

import torch

from layerbench.base import make_adapter

from .adapter import ADAPTER
from . import kernel
from .kernel import fused_qk_beta, fused_qk_beta_strided


DTYPE = torch.bfloat16


def verify_prep():
    from fla.modules.norm.l2norm import l2norm
    from fla.ops.common.gate import fused_beta_sigmoid

    for head_dim in (32, 64):
        for scale in (1.0, 2.0):
            shape = (2, 65, 4, head_dim)
            q = torch.randn(shape, device="cuda", dtype=DTYPE)
            k = torch.randn_like(q)
            beta = torch.randn(shape[:-1], device="cuda", dtype=DTYPE)
            q[:, 0] = 0
            k[:, 64] *= 1e-4
            beta[:, 0] = -20
            beta[:, 64] = 20
            q, k, beta = (tensor.requires_grad_() for tensor in (q, k, beta))
            expected = (l2norm(q), l2norm(k), fused_beta_sigmoid(beta, scale=scale))
            incoming = tuple(torch.randn_like(out) for out in expected)
            expected_grad = torch.autograd.grad(expected, (q, k, beta), incoming, retain_graph=True)
            for fn in (fused_qk_beta, fused_qk_beta_strided):
                actual = fn(q, k, beta, beta_scale=scale)
                for got, want in zip(actual, expected, strict=True):
                    torch.testing.assert_close(got, want, rtol=8e-3, atol=1e-4)
                actual_grad = torch.autograd.grad(actual, (q, k, beta), incoming)
                for got, want in zip(actual_grad, expected_grad, strict=True):
                    torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-3)
            verify_strided_layouts(q.detach(), k.detach(), beta.detach(), scale)


def verify_strided_layouts(q, k, beta, scale):
    """The strided kernel must read packed slices in place, and fall back to copies for other layouts."""
    from fla.modules.norm.l2norm import l2norm
    from fla.ops.common.gate import fused_beta_sigmoid

    b, t, h, d = q.shape
    fused = torch.empty((b, t, 3, h * d), device=q.device, dtype=q.dtype)
    fused[:, :, 0] = q.flatten(-2)
    fused[:, :, 1] = k.flatten(-2)
    sliced = [fused[:, :, i].unflatten(-1, (h, d)) for i in (0, 1)]
    transposed = [x.transpose(1, 2).contiguous().transpose(1, 2) for x in (q, k)]  # heads not packed
    expected = (l2norm(q), l2norm(k), fused_beta_sigmoid(beta, scale=scale))
    for q_in, k_in in (sliced, transposed):
        assert not q_in.is_contiguous()
        q_in, k_in, beta_in = (x.detach().requires_grad_() for x in (q_in, k_in, beta))
        actual = fused_qk_beta_strided(q_in, k_in, beta_in, beta_scale=scale)
        for got, want in zip(actual, expected, strict=True):
            assert got.is_contiguous()
            torch.testing.assert_close(got, want, rtol=8e-3, atol=1e-4)
        q_ref, k_ref, beta_ref = (x.detach().requires_grad_() for x in (q, k, beta))
        reference = fused_qk_beta(q_ref, k_ref, beta_ref, beta_scale=scale)
        incoming = tuple(torch.randn_like(out) for out in reference)
        for got, want in zip(torch.autograd.grad(actual, (q_in, k_in, beta_in), incoming),
                             torch.autograd.grad(reference, (q_ref, k_ref, beta_ref), incoming), strict=True):
            torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-3)  # same math, launch layout may differ


def verify_layer(heads, head_dim):
    params = {"heads": heads, "head_dim": head_dim, "d_model": heads * head_dim}
    for impl in ("fused_prep", "fused_strided"):
        verify_impl(params, heads, head_dim, impl)


def verify_impl(params, heads, head_dim, impl):
    native = make_adapter(ADAPTER, params, "fla", "cuda", DTYPE)
    fused = make_adapter(ADAPTER, params, impl, "cuda", DTYPE)
    fused.module.load_state_dict(native.module.state_dict(), strict=True)

    for length in (63, 64, 65, 127, 128, 129):
        x = torch.randn((1, length, params["d_model"]), device="cuda", dtype=DTYPE)
        outputs, gradients = [], []
        incoming = torch.randn_like(x)
        for adapter in (native, fused):
            adapter.module.train()
            inp = x.detach().requires_grad_()
            y = call_and_check_dispatch(adapter, "forward", inp)
            outputs.append(y.detach())
            params_by_name = dict(adapter.module.named_parameters())
            gradients.append(dict(zip(
                ["input", *params_by_name],
                torch.autograd.grad(y, (inp, *params_by_name.values()), incoming),
                strict=True,
            )))
        torch.testing.assert_close(outputs[1], outputs[0], rtol=2e-2, atol=2e-3)
        for name, grad in gradients[1].items():
            try:
                assert_grad_close(grad, gradients[0][name])
            except AssertionError as error:
                raise AssertionError(f"{impl} {heads}x{head_dim}, T={length}, gradient {name}: {error}") from error

    with torch.inference_mode():
        native.module.eval()
        fused.module.eval()
        x = torch.randn((1, 257, params["d_model"]), device="cuda", dtype=DTYPE)
        expected, native_state = call_and_check_dispatch(native, "prefill", x[:, :256])
        actual, fused_state = call_and_check_dispatch(fused, "prefill", x[:, :256])
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-3)
        compare_state(native, native_state, fused, fused_state)
        expected, native_state = call_and_check_dispatch(native, "decode", x[:, 256:], native_state)
        actual, fused_state = call_and_check_dispatch(fused, "decode", x[:, 256:], fused_state)
        torch.testing.assert_close(actual, expected, rtol=2e-2, atol=2e-3)
        compare_state(native, native_state, fused, fused_state)


def assert_grad_close(actual, expected, rel_l2=5e-3, max_outlier_fraction=1e-2):
    """Gradient parity for BF16 layers.

    FLA autotunes the L2Norm launch (rows per block, warps), so its FP32 row sums may be reduced in another order
    than in the fused kernel and a few normalized Q/K elements differ by one BF16 ulp. In weight gradients, sums with
    strong cancellation turn that into isolated element-wise outliers. The check therefore bounds the relative L2
    error and the share of element-wise outliers. For scale, stock BF16 vs FP32 gradients differ by 2-4% on these
    shapes, with 16-18% element-wise outliers (grad_noise.py).
    """
    a, b = actual.float(), expected.float()
    error = ((a - b).norm() / b.norm().clamp_min(1e-12)).item()
    outliers = (~torch.isclose(a, b, rtol=3e-2, atol=3e-3)).float().mean().item()
    if error > rel_l2 or outliers > max_outlier_fraction:
        raise AssertionError(f"relative L2 error {error:.2e} (limit {rel_l2:.0e}), "
                             f"element-wise outliers {outliers:.2e} (limit {max_outlier_fraction:.0e})")


def call_and_check_dispatch(adapter, method, *args):
    with patch.object(kernel, "fused_qk_beta", wraps=fused_qk_beta) as prep, \
            patch.object(kernel, "fused_qk_beta_strided", wraps=fused_qk_beta_strided) as strided:
        output = getattr(adapter, method)(*args)
    for impl, mock in (("fused_prep", prep), ("fused_strided", strided)):
        expected_calls = int(adapter.impl == impl and method != "decode")
        if mock.call_count != expected_calls:
            raise AssertionError(f"{adapter.impl}/{method}: expected {expected_calls} {impl} calls, got {mock.call_count}")
    return output


def compare_state(native, native_state, fused, fused_state):
    expected = native.state_tensors(native_state)
    actual = fused.state_tensors(fused_state)
    if not expected or not actual:
        raise AssertionError("both implementations must return cached tensors")
    for got, want in zip(actual, expected, strict=True):
        torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-3)


def main():
    if not torch.cuda.is_available():
        raise SystemExit("CUDA is required for the native/Fused Triton A/B check")
    torch.manual_seed(0)
    verify_prep()
    for heads, head_dim in ((4, 32), (16, 64)):
        verify_layer(heads, head_dim)
    print("GDN CUDA checks passed for fused_prep and fused_strided: preparation, strided layouts, gradients, "
          "prefill state, and subsequent decode")


if __name__ == "__main__":
    main()
