"""Use the fused preparation only inside this experiment's FLA adapter."""

from contextvars import ContextVar
from functools import wraps

from layerbench.base import Unsupported
from layerbench.fla_layers import FLAAdapter, GatedDeltaNetAdapter


# None: stock FLA; "contiguous": fused_qk_beta on contiguous copies; "strided": fused_qk_beta_strided in place.
_fused_preparation = ContextVar("gdn_fused_preparation", default=None)
_MODES = {"fused_prep": "contiguous", "fused_strided": "strided"}
ADAPTER = "experiments.gdn_prep.adapter:GatedDeltaNetPrepAdapter"


def _install_dispatch():
    import fla.layers.gated_deltanet as gdn

    native_chunk = gdn.chunk_gated_delta_rule
    if getattr(native_chunk, "_gdn_prep_dispatch", False):
        return

    @wraps(native_chunk)
    def chunk(q, k, v, g, beta, **kwargs):
        mode = _fused_preparation.get()
        if mode:
            from . import kernel

            if not (kwargs.get("use_qk_l2norm_in_kernel") and kwargs.get("use_beta_sigmoid_in_kernel")):
                raise Unsupported("the fused preparation expects the stock Gated DeltaNet Q/K and beta preparation")
            scale = 2.0 if kwargs.get("allow_neg_eigval") else 1.0
            if mode == "strided":
                q, k, beta = kernel.fused_qk_beta_strided(q, k, beta, beta_scale=scale)
            else:
                q, k, beta = kernel.fused_qk_beta(q.contiguous(), k.contiguous(), beta.contiguous(), beta_scale=scale)
            # FLA expects already-normalized inputs when both of these flags are off.
            kwargs["use_qk_l2norm_in_kernel"] = False
            kwargs["use_beta_sigmoid_in_kernel"] = False
            kwargs["allow_neg_eigval"] = False
        return native_chunk(q=q, k=k, v=v, g=g, beta=beta, **kwargs)

    chunk._gdn_prep_dispatch = True
    gdn.chunk_gated_delta_rule = chunk


class GatedDeltaNetPrepAdapter(GatedDeltaNetAdapter):
    IMPLS = ("fla", "fused_prep", "fused_strided")

    @classmethod
    def prepare(cls, impl):
        if impl in _MODES:
            if FLAAdapter._patched:
                raise Unsupported(f"{impl} requires native FLA in this process")
            _install_dispatch()

    def forward(self, x):
        token = _fused_preparation.set(_MODES.get(self.impl))
        try:
            return super().forward(x)
        finally:
            _fused_preparation.reset(token)

    def prefill(self, x, extra=0):
        token = _fused_preparation.set(_MODES.get(self.impl))
        try:
            return super().prefill(x, extra)
        finally:
            _fused_preparation.reset(token)
