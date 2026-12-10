"""CPU verifies the explicit surrogate; real CUTLASS parity is a separate GPU check."""

import sys
from pathlib import Path

import pytest
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).parent))
import fp8_linear


def cpu_dequantized_forward(value, weight, scale, bias, activation_qmax):
    return F.linear(value, (weight.float() * scale.float()).to(value.dtype), bias)


@pytest.mark.parametrize("shape", [(9, 16), (2, 7, 16)])
def test_surrogate_input_gradient_matches_explicit_bf16_reference(monkeypatch, shape):
    monkeypatch.setattr(fp8_linear, "deployment_forward", cpu_dequantized_forward)
    torch.manual_seed(17)
    weight = torch.randn(24, 16).to(torch.float8_e4m3fn)
    scale = torch.rand(24, 1)
    bias = torch.randn(24, dtype=torch.bfloat16)
    module = fp8_linear.FrozenFP8Linear(weight, scale, bias)
    value = torch.randn(shape, dtype=torch.bfloat16, requires_grad=True)
    grad = torch.randn((*shape[:-1], 24), dtype=torch.bfloat16)
    output = module(value)
    output.backward(grad)
    expected = grad @ (weight.float() * scale).to(torch.bfloat16)
    torch.testing.assert_close(value.grad, expected, rtol=0, atol=0)
    assert all(parameter.grad is None and not parameter.requires_grad for parameter in module.parameters())


def test_lora_receives_gradients_but_base_stays_frozen(monkeypatch):
    monkeypatch.setattr(fp8_linear, "deployment_forward", cpu_dequantized_forward)
    torch.manual_seed(21)
    base = fp8_linear.FrozenFP8Linear(torch.randn(24, 16).to(torch.float8_e4m3fn), torch.rand(24, 1))
    module = torch.nn.Sequential(fp8_linear.LoRAFP8Linear(base, rank=4))
    layer = module[0]
    value = torch.randn(8, 16, dtype=torch.bfloat16, requires_grad=True)
    initial = layer(value).detach()
    assert torch.equal(initial, base(value).detach())
    loss = F.mse_loss(layer(value).float(), torch.zeros_like(initial).float())
    loss.backward()
    assert torch.isfinite(value.grad).all()
    assert layer.lora_B["default"].weight.grad.float().norm() > 0
    assert layer.lora_A["default"].weight.grad is not None
    assert all(p.grad is None for p in base.parameters())
    names = set(fp8_linear.adapter_state_dict(module))
    assert names == {"0.lora_A.default.weight", "0.lora_B.default.weight"}
    before = {name: tensor.detach().clone() for name, tensor in module.named_parameters()}
    optimizer = fp8_linear.FP32StateAdamW([p for p in module.parameters() if p.requires_grad], lr=0)
    optimizer.step()
    assert all(torch.equal(parameter.view(torch.uint8), before[name].view(torch.uint8)) for name, parameter in module.named_parameters())
    assert all(value.dtype == torch.float32 for state in optimizer.state.values() for key, value in state.items() if key != "step")


def test_no_silent_cpu_deployment_fallback():
    module = fp8_linear.FrozenFP8Linear(torch.zeros(8, 16).to(torch.float8_e4m3fn), torch.ones(8, 1))
    with pytest.raises(ValueError, match="requires CUDA"):
        module(torch.ones(2, 16, dtype=torch.bfloat16))


def test_unquantized_text_refiner_adapter_keeps_base_frozen():
    base = torch.nn.Linear(16, 24, bias=False, dtype=torch.bfloat16)
    base.requires_grad_(False)
    layer = fp8_linear.LoRAFP8Linear(base, rank=4)
    value = torch.randn(5, 16, dtype=torch.bfloat16, requires_grad=True)
    prediction = layer(value)
    assert torch.equal(prediction, base(value))
    prediction.float().square().mean().backward()
    assert base.weight.grad is None
    assert layer.lora_B["default"].weight.grad.float().norm() > 0


"""/mnt/afs_1/charles/codes/5090/LightX2V-main/.venv_h3_runtime/bin/python -m pytest /mnt/afs_1/charles/codes/5090/LightX2V-main/experiments/h3_progressive/stage5/train_prepare/test_fp8_linear.py -q"""
