"""Load dry-run LoRA in production consumer mode and compare runtime FP8 merge."""

import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
WORK = ROOT / "experiments/h3_progressive"
sys.path[:0] = [str(ROOT / "tools/h3_5090"), str(WORK / "stage5/frontier")]
from run_formal import configure_environment, install_research_patches

configure_environment()
import torch
from request_measurement import H3RequestObservation
from safetensors import safe_open
from schedule import ExactScheduler, exact_cache


def compare(candidate, reference):
    output = {}
    for index, key in enumerate(["video", "audio"]):
        a, b = candidate[index].double().flatten(), reference[index].double().flatten()
        output[key] = {
            "equal": torch.equal(candidate[index], reference[index]),
            "max_abs_diff": float((a - b).abs().max()),
            "relative_l2": float((a - b).norm() / b.norm().clamp_min(1e-20)),
            "cosine": float(torch.dot(a, b) / (a.norm() * b.norm()).clamp_min(1e-30)),
        }
    return output


@torch.no_grad()
def merge_runtime_base(model, adapter):
    """Requantize in place, retaining fused-QKV/pinned-storage aliases.

    This deliberately measures the extra quantization drift. Dynamic LoRA and
    a merged/requantized FP8 weight are not assumed mathematically equivalent.
    No 32-GiB second checkpoint is written for this task-local numerical test.
    """
    from lightx2v.models.networks.minimax_h3.lora import read_lora_pairs

    roots = [model.pre_weight, *model.transformer_weights.blocks, model.post_weight]
    leaves = {module.weight_name: module for module in model._iter_weight_objects(*roots) if hasattr(module, "weight_name")}
    merged = []
    with safe_open(str(adapter), framework="pt", device="cpu") as source:
        pairs = read_lora_pairs(source)
        for prefix, (down_key, up_key, alpha) in pairs.items():
            module = leaves[prefix + ".weight"]
            down = source.get_tensor(down_key).to("cuda", torch.bfloat16)
            up = source.get_tensor(up_key).to("cuda", torch.bfloat16)
            delta = torch.mm(up, down) * (alpha / down.shape[0])
            target = getattr(module, "pin_weight", None)
            if target is None:
                target = module.weight
            # Native inference MMWeight storage is transposed [K,N].
            native = target.t().to("cuda")
            quantized = native.dtype == torch.float8_e4m3fn
            if quantized:
                scale = getattr(module, "pin_weight_scale", None)
                if scale is None:
                    scale = module.weight_scale
                native = (native.float() * scale.to("cuda").float()).to(torch.bfloat16)
            native = (native + delta).to(torch.bfloat16)
            if quantized:
                values = native.float()
                new_scale = values.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 14
                new_weight = (values / new_scale).clamp(-14, 14).to(torch.float8_e4m3fn).t()
                for attr in ["pin_weight_scale", "weight_scale"]:
                    tensor = getattr(module, attr, None)
                    if tensor is not None:
                        tensor.copy_(new_scale.to(tensor.device, tensor.dtype))
            else:
                new_weight = native.t()
            for attr in ["pin_weight", "weight"]:
                tensor = getattr(module, attr, None)
                if tensor is not None:
                    tensor.copy_(new_weight.to(tensor.device, tensor.dtype))
            merged.append(prefix)
            del native, delta, up, down, new_weight
    model._remove_lora()
    model.transformer_infer.offload_manager.need_init_first_buffer = True
    return merged


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--student", choices=["HH_a", "HH_b", "HH_c"], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--launch-record", type=Path)
    parser.add_argument("--workload-record", type=Path)
    args = parser.parse_args()
    from lightx2v import LightX2VPipeline
    from lightx2v.models.networks.minimax_h3.lora import read_lora_pairs

    args.output.mkdir(parents=True, exist_ok=False)
    with safe_open(str(args.adapter), framework="pt", device="cpu") as source:
        pairs = read_lora_pairs(source)
        nonzero_b = sum(bool(source.get_tensor(up).count_nonzero()) for _, up, _ in pairs.values())
    if nonzero_b == 0:
        raise ValueError("An all-zero adapter cannot validate the nonzero consumer/merge path")
    config = json.loads((WORK / "stage1/baseline/config.json").read_text())
    config.pop("device_mesh", None)
    config.update(json.loads((WORK / "stage5/frontier/variants.json").read_text())[args.student])
    config.update(changing_resolution=False, warmup=False, use_compile=False, lora_mode="consumer", lora_configs=[{"path": str(args.adapter.resolve()), "strength": 1.0}])
    install_research_patches(config, args.output)
    manifest = json.loads((WORK / "eval_set.json").read_text())
    item = next(row for row in manifest["prompts"] if row["id"] == "F01_CLAP")
    inputs = dict(task=item["task"], prompt=item["prompt"], seed=0, num_frames=item["num_frames"], size=item["size"])
    inputs.update({key: str(ROOT / value["path"]) for key, value in item["inputs"].items()})
    results = {}
    with LightX2VPipeline(config) as pipe:
        runner = pipe.runner
        scheduler = ExactScheduler(pipe.config)
        runner.scheduler = scheduler
        runner.model.set_scheduler(scheduler)
        cache, norm = exact_cache(pipe.config, scheduler)
        runner.model.transformer_infer._adaln_cache = cache
        runner.model.transformer_infer._norm_out_cache = norm
        observation = H3RequestObservation(runner)
        for variant in ["consumer", "separate", "merged_fp8"]:
            if variant == "separate":
                runner.model.transformer_infer.use_lora_consumer = False
            if variant == "merged_fp8":
                merged = merge_runtime_base(runner.model, args.adapter)
                results["merged_projections"] = len(merged)
                # Removing dynamic LoRA restores the ordinary two-step cache;
                # restore this exact HH_c/HH_b subset before its second step.
                runner.model.transformer_infer._adaln_cache = cache
                runner.model.transformer_infer._norm_out_cache = norm
            observation.reset()
            pipe.generate(save_result_path=str(args.output / f"{variant}.mp4"), **inputs)
            torch.cuda.synchronize()
            finals = tuple(value.cpu() for value in observation.finals)
            torch.save(dict(zip(["video", "audio"], finals)), args.output / f"{variant}_latents.pt")
            if variant == "consumer":
                reference = finals
            else:
                results[variant + "_vs_consumer"] = compare(finals, reference)
        observation.detach()
    results.update(
        adapter=str(args.adapter),
        nonzero_adapter_projections=nonzero_b,
        source="real frozen F01 seed0 124frame inference",
        n_prompt_seed_pairs=1,
        student=args.student,
        consumer_load_succeeded=True,
        merged_checkpoint_exported=False,
        merge_scope="Task-local in-memory dequantize+BF16 LoRA merge+qmax14 requantization; not an exactness assumption",
        quality_approved=False,
    )
    (args.output / "report.json").write_text(json.dumps(results, indent=2) + "\n")
    if args.workload_record:
        torch.cuda.synchronize()
        record = json.loads(args.launch_record.read_text())
        record.update(end=time.monotonic(), scope="adapter consumer/separate/FP8 merge inference through pipeline close and final CUDA synchronization")
        temporary = args.workload_record.with_name(args.workload_record.name + ".tmp")
        temporary.write_text(json.dumps(record, indent=2) + "\n")
        temporary.replace(args.workload_record)
        time.sleep(4)
    print("ADAPTER_VALIDATION", json.dumps(results), flush=True)


if __name__ == "__main__":
    main()
