"""Inspect the real H3/adapter shapes on meta; no fake training claims."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "runtime/h3_train/overlay"), str(ROOT / "runtime/h3_train/diffusers-f112184d8b888456b66e2f68e2b79c698cb5de39/src")]
import huggingface_hub
import torch
from diffusers import MiniMaxH3Transformer3DModel
from peft import LoraConfig, inject_adapter_in_model
from safetensors import safe_open

model_root = Path("/mnt/afs_1/charles/models/MiniMax-H3-root/transformer")
config = json.loads((model_root / "config.json").read_text())
with torch.device("meta"):
    model = MiniMaxH3Transformer3DModel.from_config(config)
base_parameters = sum(p.numel() for p in model.parameters())
adapter = Path("/mnt/afs_1/charles/models/Minimax-h3-Turbo-SLA/minimax_h3_fl2v_turbo_4step_v0.1_768p_sla_bf16.safetensors")
with safe_open(adapter, framework="pt", device="cpu") as source:
    keys = list(source.keys())
    prefixes = sorted(k.removesuffix(".lora_A.default.weight") for k in keys if k.endswith(".lora_A.default.weight"))
    ranks = {source.get_slice(k).get_shape()[0] for k in keys if k.endswith(".lora_A.default.weight")}
    if ranks != {128}:
        raise ValueError(ranks)
    shapes = {name: tuple(parameter.shape) for name, parameter in model.named_parameters()}
    for prefix in prefixes:
        down = source.get_slice(prefix + ".lora_A.default.weight").get_shape()
        up = source.get_slice(prefix + ".lora_B.default.weight").get_shape()
        expected = (up[0], down[1])
        if shapes.get(prefix + ".weight") != expected:
            raise ValueError((prefix, expected, shapes.get(prefix + ".weight")))
    lora_parameters = sum(torch.tensor(source.get_slice(k).get_shape()).prod().item() for k in keys)
with torch.device("meta"):
    inject_adapter_in_model(LoraConfig(r=128, lora_alpha=128, target_modules=prefixes), model)
trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
if trainable != lora_parameters:
    raise ValueError((trainable, lora_parameters))
# A meta model can validate architecture/key contracts, not numerical parity.
result = {
    "diffusers_revision": "f112184d8b888456b66e2f68e2b79c698cb5de39",
    "huggingface_hub": huggingface_hub.__version__,
    "base_parameters": base_parameters,
    "adapter_rank": 128,
    "adapter_alpha_from_deployment": 128,
    "matched_adapter_projections": len(prefixes),
    "adapter_parameters": trainable,
    "base_bf16_gib": base_parameters * 2 / 2**30,
    "lora_weights_grad_adam_fp32_gib": trainable * (2 + 2 + 8) / 2**30,
    "two_gpu_total_gib": 32607 * 2 / 1024,
    "numerical_parity_verified": False,
    "training_steps": 0,
    "conclusion": "Architecture and adapter shape contracts pass. Full-GPU two-card training has insufficient headroom for activations/all-gathers; CPU offload or a different sharding/quantized-training path is required. No repair checkpoint has been trained.",
}
(ROOT / "experiments/h3_progressive/training_preflight.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
