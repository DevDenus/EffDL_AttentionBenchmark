"""Use the fused preparation only inside this experiment's FLA adapter."""

from contextvars import ContextVar
from functools import wraps

from layerbench.base import Unsupported
from layerbench.fla_layers import FLAAdapter, GatedDeltaNetAdapter


_fused_preparation = ContextVar("gdn_fused_preparation", default=False)
ADAPTER = "experiments.gdn_prep.adapter:GatedDeltaNetPrepAdapter"


def _install_dispatch():
    import fla.layers.gated_deltanet as gdn

    native_chunk = gdn.chunk_gated_delta_rule
    if getattr(native_chunk, "_gdn_prep_dispatch", False):
        return

    @wraps(native_chunk)
    def chunk(q, k, v, g, beta, **kwargs):
        if _fused_preparation.get():
            from .kernel import fused_qk_beta

            if not (kwargs.get("use_qk_l2norm_in_kernel") and kwargs.get("use_beta_sigmoid_in_kernel")):
                raise Unsupported("fused_prep expects the stock Gated DeltaNet Q/K and beta preparation")
            scale = 2.0 if kwargs.get("allow_neg_eigval") else 1.0
            q, k, beta = fused_qk_beta(q.contiguous(), k.contiguous(), beta.contiguous(), beta_scale=scale)
            # FLA expects already-normalized inputs when both of these flags are off.
            kwargs["use_qk_l2norm_in_kernel"] = False
            kwargs["use_beta_sigmoid_in_kernel"] = False
            kwargs["allow_neg_eigval"] = False
        return native_chunk(q=q, k=k, v=v, g=g, beta=beta, **kwargs)

    chunk._gdn_prep_dispatch = True
    gdn.chunk_gated_delta_rule = chunk


class GatedDeltaNetPrepAdapter(GatedDeltaNetAdapter):
    IMPLS = ("fla", "fused_prep")

    @classmethod
    def prepare(cls, impl):
        if impl == "fused_prep":
            if FLAAdapter._patched:
                raise Unsupported("fused_prep requires native FLA in this process")
            _install_dispatch()

    def forward(self, x):
        token = _fused_preparation.set(self.impl == "fused_prep")
        try:
            return super().forward(x)
        finally:
            _fused_preparation.reset(token)

    def prefill(self, x, extra=0):
        token = _fused_preparation.set(self.impl == "fused_prep")
        try:
            return super().prefill(x, extra)
        finally:
            _fused_preparation.reset(token)
