"""Veda learned block-sparse attention for MiniMax-H3 experiments.

The upstream Veda implementation is kept in ``third_party/Veda-on-ComfyUI``.
This adapter reuses its predictor, H3 tiling contract, and SM120 Triton INT8
backend while exposing LightX2V's attention-weight interface.
"""

from __future__ import annotations

import sys
import weakref
from pathlib import Path

import torch

from lightx2v.utils.registry_factory import ATTN_WEIGHT_REGISTER

from .template import AttnWeightTemplate


def _veda_root() -> Path:
    return Path(__file__).resolve().parents[4] / "third_party" / "Veda-on-ComfyUI"


def _load_veda():
    root = str(_veda_root())
    if root not in sys.path:
        sys.path.insert(0, root)
    from veda_comfy import backends, hardware
    from veda_comfy.core import h3_layout
    from veda_comfy.core.bundle import load_bundle
    from veda_comfy.core.engine import VedaEngine
    from veda_comfy.core.selection import Budget

    return backends, hardware, h3_layout, load_bundle, VedaEngine, Budget


_INSTANCES = weakref.WeakSet()
_CURRENT_LAYOUT = None


def set_veda_layout(layout) -> None:
    """Publish the current H3 scheduler layout to all Veda attention calls."""
    global _CURRENT_LAYOUT
    _CURRENT_LAYOUT = layout
    for instance in tuple(_INSTANCES):
        instance.reset_layout(layout)


class VedaAttnWeight(AttnWeightTemplate):
    """LightX2V adapter around the released Veda H3 predictor bundle."""

    def __init__(self, config=None):
        super().__init__("veda")
        config = dict(config or {})
        self.config = config
        self.predictor_path = config.get("predictor_path")
        if not self.predictor_path:
            raise ValueError("veda_attn requires predictor_path")
        generated = float(config.get("generated_sparsity", 90.0))
        reference = float(config.get("reference_sparsity", generated))
        if not 0.0 <= generated < 100.0 or not 0.0 <= reference < 100.0:
            raise ValueError("Veda sparsity must be in [0, 100)")
        backends, _, _, load_bundle, VedaEngine, Budget = _load_veda()
        self._h3_layout = None
        self._spec = None
        self.bundle = load_bundle(self.predictor_path)
        self.device = torch.device("cuda", torch.cuda.current_device())
        resolution = backends.resolve(self.device)
        if resolution.backend is None:
            raise RuntimeError(f"Veda backend unavailable: {resolution.report()}")
        self.engine = VedaEngine(
            self.bundle,
            Budget.sparsity(generated),
            Budget.sparsity(reference),
            resolution.backend,
            self.device,
        )
        self._h3_layout_cls = type("VedaH3Layout", (), {})
        _INSTANCES.add(self)
        if _CURRENT_LAYOUT is not None:
            self.reset_layout(_CURRENT_LAYOUT)

    def reset_layout(self, layout) -> None:
        self._h3_layout = layout
        self._spec = None
        self.engine.reset()

    def _layout_spec(self):
        if self._h3_layout is None:
            raise RuntimeError("Veda H3 layout was not installed before attention")
        if self._spec is None:
            self._spec = self.engine.layout_spec(self._h3_layout)
        return self._spec

    def apply(self, q, k, v, cu_seqlens_q=None, cu_seqlens_kv=None, max_seqlen_q=None, max_seqlen_kv=None, **kwargs):
        del cu_seqlens_q, cu_seqlens_kv, max_seqlen_q, max_seqlen_kv
        layer = int(kwargs.get("block_idx", 0))
        spec = self._layout_spec()
        choice = self.engine.plan_for(spec)
        out = self.engine.attention(q, k, v, layer, spec, choice.plan)
        return out.reshape(out.shape[0], -1)

    def to_cpu(self, non_blocking=False):
        del non_blocking

    def to_cuda(self, non_blocking=False):
        del non_blocking


@ATTN_WEIGHT_REGISTER("veda_attn")
class RegisteredVedaAttnWeight(VedaAttnWeight):
    pass
