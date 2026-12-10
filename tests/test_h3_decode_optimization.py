"""CPU shape/dtype contracts; GPU replay establishes actual kernel support."""

import importlib.util
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("decode_optimizations", ROOT / "lightx2v/models/video_encoders/hf/minimax_h3/decode_optimizations.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


class FakeFp8(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.fp8_activation_qmax = None

    def enable_fp8_f16_accum(self, qmax):
        self.fp8_activation_qmax = qmax


def test_only_core_linears_are_replaced_not_boundaries_or_norms():
    decoder = torch.nn.Module()
    decoder.proj_in = torch.nn.Linear(4, 4)
    decoder.proj_out = torch.nn.Linear(4, 4)
    decoder.transformer_blocks = torch.nn.ModuleList([torch.nn.Sequential(torch.nn.Linear(4, 6), torch.nn.LayerNorm(6), torch.nn.Linear(6, 4, bias=False))])
    original = decoder.transformer_blocks[0][0].weight.detach().clone()
    vae = SimpleNamespace(execution_device=torch.device("cuda"), quant_scheme="fp8-f16-accum", decoder=decoder, _make_fp8_linear=lambda layer: FakeFp8())
    count = module.quantize_decoder_blocks(vae)
    assert count == 2 and isinstance(decoder.proj_in, torch.nn.Linear) and isinstance(decoder.proj_out, torch.nn.Linear)
    assert isinstance(decoder.transformer_blocks[0][1], torch.nn.LayerNorm)
    q = decoder.transformer_blocks[0][0]
    assert q.weight.dtype == torch.float8_e4m3fn and q.weight_scale.shape == (6, 1)
    torch.testing.assert_close(q.weight.float() * q.weight_scale, original, rtol=0.1, atol=0.02)
    assert q.fp8_activation_qmax == 14


def test_unavailable_fp8_kernel_is_not_silent_fallback():
    decoder = SimpleNamespace(transformer_blocks=[torch.nn.Sequential(torch.nn.Linear(4, 4))])

    class Missing(FakeFp8):
        def enable_fp8_f16_accum(self, qmax):
            pass

    vae = SimpleNamespace(execution_device=torch.device("cuda"), quant_scheme="fp8-f16-accum", decoder=decoder, _make_fp8_linear=lambda layer: Missing())
    with pytest.raises(RuntimeError, match="unavailable"):
        module.quantize_decoder_blocks(vae)


"""/mnt/afs_1/charles/codes/5090/LightX2V-main/.venv_h3_runtime/bin/python -m pytest /mnt/afs_1/charles/codes/5090/LightX2V-main/tests/test_h3_decode_optimization.py -q"""
