"""Frozen deployment FP8 forward with an explicit BF16 input-gradient surrogate.

The quantizer/CUTLASS operation has no derivative. This implements the requested
surrogate dX = dY @ dequantized_W, not the derivative of activation rounding.
There is no CPU fallback in deployment_forward.
"""

import math

import torch
from torch import nn
from torch.nn import functional as F


def deployment_forward(value, weight, scale, bias, activation_qmax):
    if value.device.type != "cuda":
        raise ValueError("deployment FP8 forward requires CUDA; CPU tests explicitly replace this function")
    if activation_qmax is None:
        from lightx2v.common.ops.mm.sgl_kernel import sgl_fp8_per_token_quant, sgl_fp8_scaled_mm

        quantized, input_scale = sgl_fp8_per_token_quant(value.reshape(-1, value.shape[-1]))
        output = sgl_fp8_scaled_mm(quantized, weight.t(), input_scale, scale.float(), value.dtype, bias)
        return output.reshape(*value.shape[:-1], weight.shape[0])
    from lightx2v.common.ops.mm.fp8_f16_accum import fp8_f16_accum_linear

    return fp8_f16_accum_linear(value, weight.t(), scale, bias, activation_qmax)


class FrozenFP8Function(torch.autograd.Function):
    @staticmethod
    def forward(ctx, value, weight, scale, bias, activation_qmax):
        ctx.save_for_backward(weight, scale)
        ctx.input_dtype = value.dtype
        return deployment_forward(value, weight, scale, bias, activation_qmax)

    @staticmethod
    def backward(ctx, grad_output):
        weight, scale = ctx.saved_tensors
        # Reconstruct only this projection, and release it after the matmul.
        # FSDP must rematerialize the projection before this backward executes.
        dequantized = (weight.float() * scale.float()).to(torch.bfloat16)
        grad_input = torch.matmul(grad_output.to(torch.bfloat16), dequantized)
        return grad_input.to(ctx.input_dtype), None, None, None, None


class FrozenFP8Linear(nn.Module):
    def __init__(self, weight, scale, bias=None, activation_qmax=7.0):
        super().__init__()
        if weight.ndim != 2 or weight.dtype != torch.float8_e4m3fn or scale.shape != (weight.shape[0], 1):
            raise ValueError("Expected FP8 [out,in] weight and per-output [out,1] scale")
        self.weight = nn.Parameter(weight, requires_grad=False)
        self.weight_scale = nn.Parameter(scale, requires_grad=False)
        self.bias = nn.Parameter(bias, requires_grad=False) if bias is not None else None
        self.out_features, self.in_features = weight.shape
        self.activation_qmax = activation_qmax

    def forward(self, value):
        return FrozenFP8Function.apply(value, self.weight, self.weight_scale, self.bias, self.activation_qmax)


class LoRAFP8Linear(nn.Module):
    """Names match Turbo's .lora_A.default.weight/.lora_B.default.weight."""

    def __init__(self, base_layer, rank, alpha=None, device=None):
        super().__init__()
        self.base_layer = base_layer
        self.rank = rank
        self.alpha = rank if alpha is None else alpha
        self.lora_A = nn.ModuleDict({"default": nn.Linear(base_layer.in_features, rank, bias=False, dtype=torch.bfloat16, device=device)})
        self.lora_B = nn.ModuleDict({"default": nn.Linear(rank, base_layer.out_features, bias=False, dtype=torch.bfloat16, device=device)})
        nn.init.kaiming_uniform_(self.lora_A["default"].weight, a=math.sqrt(5))
        nn.init.zeros_(self.lora_B["default"].weight)

    @property
    def weight(self):
        return self.base_layer.weight

    def forward(self, value):
        base = self.base_layer(value)
        delta = F.linear(F.linear(value.to(torch.bfloat16), self.lora_A["default"].weight), self.lora_B["default"].weight)
        return base + delta.to(base.dtype) * (self.alpha / self.rank)


def adapter_state_dict(module):
    return {name: value.detach().cpu().contiguous() for name, value in module.state_dict().items() if ".lora_A.default.weight" in name or ".lora_B.default.weight" in name}


class FP32StateAdamW(torch.optim.Optimizer):
    """BF16 LoRA/gradient plus FP32 moments, matching the memory preflight."""

    def __init__(self, parameters, lr=0, betas=(0.9, 0.999), eps=1e-8):
        super().__init__(parameters, dict(lr=lr, betas=betas, eps=eps))

    @torch.no_grad()
    def step(self):
        for group in self.param_groups:
            beta1, beta2 = group["betas"]
            for parameter in group["params"]:
                if parameter.grad is None:
                    continue
                state = self.state[parameter]
                if not state:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(parameter, dtype=torch.float32)
                    state["exp_avg_sq"] = torch.zeros_like(parameter, dtype=torch.float32)
                state["step"] += 1
                grad = parameter.grad.float()
                state["exp_avg"].mul_(beta1).add_(grad, alpha=1 - beta1)
                state["exp_avg_sq"].mul_(beta2).addcmul_(grad, grad, value=1 - beta2)
                moment = state["exp_avg"] / (1 - beta1 ** state["step"])
                variance = state["exp_avg_sq"] / (1 - beta2 ** state["step"])
                update = moment / (variance.sqrt() + group["eps"])
                parameter.add_(update.to(parameter.dtype), alpha=-group["lr"])
