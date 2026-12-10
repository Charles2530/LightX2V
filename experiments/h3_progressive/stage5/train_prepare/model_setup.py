"""Task-local FP8 Diffusers bridge; no change to the inference model classes."""

import json
import struct
import sys
from pathlib import Path

import torch
from torch import nn

ROOT = Path(__file__).resolve().parents[4]
WORK = ROOT / "experiments/h3_progressive"
CONFIG = json.loads((WORK / "stage1/baseline/config.json").read_text())
MODEL_CONFIG = json.loads((Path(CONFIG["dit_original_ckpt"]) / "config.json").read_text())
CHECKPOINT = Path(CONFIG["dit_quantized_ckpt"])
sys.path[:0] = [str(ROOT / "runtime/h3_train/overlay"), str(ROOT / "runtime/h3_train/diffusers-f112184d8b888456b66e2f68e2b79c698cb5de39/src")]
from fp8_linear import FrozenFP8Linear, LoRAFP8Linear


def checkpoint_header():
    with CHECKPOINT.open("rb") as handle:
        size = struct.unpack("<Q", handle.read(8))[0]
        return json.loads(handle.read(size))


def adapter_targets():
    from safetensors import safe_open

    path = Path("/mnt/afs_1/charles/models/Minimax-h3-Turbo-SLA/minimax_h3_fl2v_turbo_4step_v0.1_768p_sla_bf16.safetensors")
    with safe_open(str(path), framework="pt", device="cpu") as source:
        return sorted(key.removesuffix(".lora_A.default.weight") for key in source.keys() if key.endswith(".lora_A.default.weight"))


class CachedModulation(nn.Module):
    def __init__(self, table):
        super().__init__()
        self.register_buffer("table", table, persistent=False)

    def forward(self, temb):
        return self.table.chunk(6, dim=-1)


class CachedProjection(nn.Module):
    def __init__(self, table):
        super().__init__()
        self.register_buffer("table", table, persistent=False)

    def forward(self, value):
        return self.table


def create_meta_model(rank, attention_only=False, cached_modulations=None, norm_out_modulation=None):
    import diffusers.models.transformers.transformer_minimax_h3 as implementation

    header = checkpoint_header()
    targets = set(adapter_targets())
    if attention_only:
        targets = {name for name in targets if ".attn." in name}
    with torch.device("meta"):
        model = implementation.MiniMaxH3Transformer3DModel.from_config(MODEL_CONFIG)
    model.requires_grad_(False)
    dtype_map = {"F32": torch.float32, "BF16": torch.bfloat16, "F8_E4M3": torch.float8_e4m3fn}
    # Preserve checkpoint precision for all ordinary, unquantized parameters.
    for name, value in list(model.named_parameters()):
        if name not in header:
            raise KeyError(name)
        parent_name, _, child = name.rpartition(".")
        model.get_submodule(parent_name)._parameters[child] = nn.Parameter(torch.empty(value.shape, device="meta", dtype=dtype_map[header[name]["dtype"]]), requires_grad=False)
    quantized = []
    for name, module in list(model.named_modules()):
        if not isinstance(module, nn.Linear):
            continue
        if header[name + ".weight"]["dtype"] != "F8_E4M3":
            if name in targets:
                parent_name, _, child = name.rpartition(".")
                setattr(model.get_submodule(parent_name), child, LoRAFP8Linear(module, rank=rank, alpha=rank, device="meta"))
            continue
        quantized.append(name)
        scale_key = name + ".weight_scale"
        scale = torch.empty(header[scale_key]["shape"], device="meta", dtype=dtype_map[header[scale_key]["dtype"]])
        # Exactly the six main projections use activation qmax=7/F16 accum;
        # AdaLN/context/refiner projections retain the deployed SGL path.
        optimized = name.startswith("transformer_blocks.") and name.endswith((".attn.to_q", ".attn.to_k", ".attn.to_v", ".attn.to_out.0", ".ff.net.0.proj", ".ff.net.2"))
        linear = FrozenFP8Linear(module.weight, scale, module.bias, activation_qmax=7.0 if optimized else None)
        if name in targets:
            linear = LoRAFP8Linear(linear, rank=rank, alpha=rank, device="meta")
        parent_name, _, child = name.rpartition(".")
        setattr(model.get_submodule(parent_name), child, linear)
    if cached_modulations is not None:
        if len(cached_modulations) != len(model.transformer_blocks) or norm_out_modulation is None:
            raise ValueError("All block and final-norm modulation tables are required")
        for block, table in zip(model.transformer_blocks, cached_modulations, strict=True):
            block.adaln_proj = CachedModulation(table)
        model.norm_out.linear = CachedProjection(norm_out_modulation)

    original_dtype = implementation.get_parameter_dtype

    def activation_dtype(module):
        if isinstance(module, (FrozenFP8Linear, LoRAFP8Linear, CachedProjection)):
            return torch.bfloat16
        return original_dtype(module)

    # The upstream forward queries weight.dtype to cast its input. FP8 storage
    # has a BF16 activation contract, so patch only this task-local module.
    implementation.get_parameter_dtype = activation_dtype
    model.set_attention_backend("native")
    model.enable_gradient_checkpointing()
    return model, {
        "quantized_linears_before_cached_adaln": len(quantized),
        "adapter_targets": sorted(targets),
        "rank": rank,
        "attention_only": attention_only,
        "cached_adaln": cached_modulations is not None,
        "frozen_parameter_storage_gib": sum(parameter.numel() * parameter.element_size() for parameter in model.parameters() if not parameter.requires_grad) / 2**30,
    }


def checkpoint_key(model_key):
    return model_key.replace(".base_layer.", ".")


def load_single_checkpoint_shards(model, device):
    """Read this rank's indexed slices directly, avoiding 64 GiB materialization."""
    from safetensors import safe_open
    from torch.distributed.tensor import DTensor
    from torch.distributed.tensor._utils import compute_local_shape_and_global_offset

    with safe_open(str(CHECKPOINT), framework="pt", device="cpu") as source:
        for name, template in list(model.named_parameters()):
            sharded = isinstance(template, DTensor)
            if sharded:
                shape, offset = compute_local_shape_and_global_offset(template.shape, template.device_mesh, template.placements)
            else:
                shape, offset = tuple(template.shape), (0,) * template.ndim
            if ".lora_" in name:
                value = torch.empty(shape, dtype=template.dtype, device=device)
                if ".lora_A." in name:
                    # Same deterministic full initialization sliced by rank.
                    full = torch.empty(tuple(template.shape), dtype=template.dtype, device="cpu")
                    generator = torch.Generator().manual_seed(1307 + sum(name.encode()))
                    full.uniform_(-(template.shape[-1] ** -0.5), template.shape[-1] ** -0.5, generator=generator)
                    slices = tuple(slice(start, start + count) for start, count in zip(offset, shape))
                    value.copy_(full[slices])
                else:
                    value.zero_()
            else:
                key = checkpoint_key(name)
                slices = tuple(slice(start, start + count) for start, count in zip(offset, shape))
                value = source.get_slice(key)[slices].contiguous().to(device=device, dtype=template.dtype)
            if sharded:
                value = DTensor.from_local(value, template.device_mesh, template.placements, run_check=False, shape=template.shape, stride=template.stride())
            # Follow the repository's FSDP2 deferred loader: assign the local
            # DTensor via load_state_dict, allowing the FSDP hooks to refresh.
            model.load_state_dict({name: value}, strict=False, assign=True)
    rope = model.rope
    rope.inv_freq = 1.0 / (CONFIG["rope_theta"] ** (torch.arange(0, 2 * CONFIG["rope_freq_dim"], 2, dtype=torch.float32, device=device) / (2 * CONFIG["rope_freq_dim"])))


def cpu_inventory(output):
    import math

    header = checkpoint_header()
    base_bytes = sum(value["data_offsets"][1] - value["data_offsets"][0] for name, value in header.items() if name != "__metadata__")
    cached_base_bytes = sum(
        value["data_offsets"][1] - value["data_offsets"][0] for name, value in header.items() if name != "__metadata__" and ".adaln_proj." not in name and not name.startswith("norm_out.linear.")
    )
    shapes = {name: value["shape"] for name, value in header.items() if name != "__metadata__"}
    rows = []
    for rank in [128, 64]:
        for attention_only in [False, True]:
            model, metadata = create_meta_model(rank, attention_only)
            trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
            expected = sum(rank * sum(shapes[name + ".weight"]) for name in metadata["adapter_targets"])
            if trainable != expected:
                raise AssertionError((trainable, expected, "Missing or unexpected adapter projection"))
            for frames in [124, 243]:
                # Exact latent frame rule, actual text count obtained from capture.
                latent_frames = (frames - 5) // 17 * 5 + 2
                video_rows = latent_frames * 48 * 84 // 4
                audio_rows = round(frames / 24 * 40) * 2
                minimum_hidden_checkpoint_gib = (video_rows + audio_rows) * 5376 * 2 * 50 / 2**30
                rows.append(
                    {
                        "rank": rank,
                        "attention_only": attention_only,
                        "adapter_projections": len(metadata["adapter_targets"]),
                        "trainable_parameters": trainable,
                        "frames": frames,
                        "video_rows": video_rows,
                        "audio_rows": audio_rows,
                        "base_storage_total_gib": base_bytes / 2**30,
                        "lora_weight_grad_adam_total_gib": trainable * 12 / 2**30,
                        "per_rank_base_plus_lora_gib": (base_bytes + trainable * 12) / 2 / 2**30,
                        "per_rank_cached_adaln_base_plus_lora_gib": (cached_base_bytes + trainable * 12) / 2 / 2**30,
                        "per_rank_checkpoint_hidden_lower_bound_gib": minimum_hidden_checkpoint_gib,
                        "memory_is_estimate": True,
                        "actual_gpu_peak_gib": None,
                    }
                )
    result = {
        "quant_checkpoint": str(CHECKPOINT),
        "checkpoint_storage_gib": base_bytes / 2**30,
        "tensor_elements": sum(math.prod(shape) for shape in shapes.values()),
        "rows": rows,
        "training_steps": 0,
        "dryrun_steps": 0,
        "numerical_alignment": "not_yet_measured",
    }
    Path(output).write_text(json.dumps(result, indent=2) + "\n")
    return result


if __name__ == "__main__":
    result = cpu_inventory(Path(__file__).parent / "cpu_inventory.json")
    print(json.dumps(result, indent=2))
