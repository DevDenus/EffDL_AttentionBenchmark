"""Compare preparation, training gradients, and cached GDN outputs on CUDA."""

from unittest.mock import patch

import torch

from layerbench.base import make_adapter

from .adapter import ADAPTER
from . import kernel
from .kernel import fused_qk_beta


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
            actual = fused_qk_beta(q, k, beta, beta_scale=scale)
            for got, want in zip(actual, expected, strict=True):
                torch.testing.assert_close(got, want, rtol=8e-3, atol=1e-4)
            incoming = tuple(torch.randn_like(out) for out in expected)
            expected_grad = torch.autograd.grad(expected, (q, k, beta), incoming)
            actual_grad = torch.autograd.grad(actual, (q, k, beta), incoming)
            for got, want in zip(actual_grad, expected_grad, strict=True):
                torch.testing.assert_close(got, want, rtol=2e-2, atol=2e-3)


def verify_layer(heads, head_dim):
    params = {"heads": heads, "head_dim": head_dim, "d_model": heads * head_dim}
    native = make_adapter(ADAPTER, params, "fla", "cuda", DTYPE)
    fused = make_adapter(ADAPTER, params, "fused_prep", "cuda", DTYPE)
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
                torch.testing.assert_close(grad, gradients[0][name], rtol=3e-2, atol=3e-3)
            except AssertionError as error:
                raise AssertionError(f"{heads}x{head_dim}, T={length}, gradient {name}: {error}") from error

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


def call_and_check_dispatch(adapter, method, *args):
    with patch.object(kernel, "fused_qk_beta", wraps=fused_qk_beta) as prep:
        output = getattr(adapter, method)(*args)
    expected_calls = int(adapter.impl == "fused_prep" and method != "decode")
    if prep.call_count != expected_calls:
        raise AssertionError(f"{adapter.impl}/{method}: expected {expected_calls} fused calls, got {prep.call_count}")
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
    print("GDN CUDA checks passed for preparation, gradients, prefill state, and subsequent decode")


if __name__ == "__main__":
    main()
