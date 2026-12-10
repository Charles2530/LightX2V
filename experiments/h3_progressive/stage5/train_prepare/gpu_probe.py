"""Bounded-by-launcher real-input projection checks and full FSDP2 dry runs."""

import argparse
import datetime
import json
import math
import os
import resource
import sys
import time
import traceback
from pathlib import Path
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "tools/h3_5090"))
from run_formal import configure_environment

configure_environment()
import torch
from fp8_linear import FP32StateAdamW, FrozenFP8Linear, deployment_forward
from model_setup import CHECKPOINT, CONFIG, create_meta_model, load_single_checkpoint_shards
from torch.nn import functional as F


def cosine(a, b):
    a, b = a.double().flatten(), b.double().flatten()
    return float(torch.dot(a, b) / (torch.linalg.vector_norm(a) * torch.linalg.vector_norm(b)).clamp_min(1e-30))


def projection_probe(data, output, projection_inputs):
    from safetensors import safe_open

    results = []
    if sorted(projection_inputs) != list(range(CONFIG["num_layers"])):
        raise ValueError("Expected real projection activations from every transformer layer")
    with safe_open(str(CHECKPOINT), framework="pt", device="cpu") as source:
        for index, name in ((index, name) for index in range(CONFIG["num_layers"]) for name in ["attn.to_q", "attn.to_k", "attn.to_v"]):
            key = f"transformer_blocks.{index}." + name
            weight = source.get_tensor(key + ".weight").to("cuda")
            scale = source.get_tensor(key + ".weight_scale").to("cuda")
            value = projection_inputs[index].to("cuda").detach().requires_grad_(True)
            layer = FrozenFP8Linear(weight, scale)
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            prediction = layer(value)
            with torch.no_grad():
                inference = deployment_forward(value, weight, scale, None, 7.0)
            grad = torch.randn_like(prediction)
            prediction.backward(grad)
            expected_grad = grad.to(torch.bfloat16) @ (weight.float() * scale.float()).to(torch.bfloat16)
            torch.cuda.synchronize()
            error = float((value.grad.float() - expected_grad.float()).norm() / expected_grad.float().norm().clamp_min(1e-20))
            result = {
                "projection": key,
                "source": "dedicated real request, this layer's first16 normalized/modulated norm1 rows; shared Q/K/V projection input",
                "input_shape": list(value.shape),
                "weight_shape": list(weight.shape),
                "forward_equal_vs_production_function": torch.equal(prediction, inference),
                "forward_cosine": cosine(prediction, inference),
                "grad_input_relative_l2_vs_dequant_bf16": error,
                "grad_input_cosine": cosine(value.grad, expected_grad),
                "base_has_grad": weight.grad is not None or scale.grad is not None,
                "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
                "elapsed_s": time.perf_counter() - started,
            }
            assert result["forward_equal_vs_production_function"] and error == 0 and not result["base_has_grad"]
            results.append(result)
            print("PROJECTION_PROBE", json.dumps(result), flush=True)
            del value, prediction, inference, expected_grad, layer, grad, weight, scale
            torch.cuda.empty_cache()
    output.write_text(
        json.dumps({"status": "complete", "scope": "all50 transformer-layer Q/K/V projection surrogate checks; not attention/FFN/full-model parity", "results": results}, indent=2) + "\n"
    )


def block_probe(data, output, index=0, backward=True):
    from safetensors import safe_open

    from lightx2v.models.networks.minimax_h3.infer.transformer_infer import MiniMaxH3TransformerInfer
    from lightx2v.models.networks.minimax_h3.weights.transformer_weights import MiniMaxH3TransformerBlockWeights

    model, _ = create_meta_model(rank=64, attention_only=True)
    block = model.transformer_blocks[index]
    del model
    prefix = f"transformer_blocks.{index}."
    with safe_open(str(CHECKPOINT), framework="pt", device="cpu") as source:
        state = {key: source.get_tensor(key).to("cuda") for key in source.keys() if key.startswith(prefix)}
    for name, parameter in list(block.named_parameters()):
        if ".lora_" in name:
            value = torch.zeros(parameter.shape, dtype=parameter.dtype, device="cuda")
            if ".lora_A." in name:
                value.uniform_(-(parameter.shape[-1] ** -0.5), parameter.shape[-1] ** -0.5)
        else:
            value = state[prefix + name.replace(".base_layer.", ".")]
        block.load_state_dict({name: value}, assign=True, strict=False)
    hidden = data["hidden_states"].to("cuda")
    modulation = (data["all_modulations"][index] if "all_modulations" in data else data["modulation"]).to("cuda")
    indices = data["adaln_indices"].to("cuda")
    rope = tuple(value.to("cuda") for value in data["rotary_emb"])
    projection_inputs = {}
    handles = []
    if not backward:
        for name, module in block.named_modules():
            if isinstance(module, FrozenFP8Linear):

                def capture(module, inputs, name=name):
                    projection_inputs[name] = inputs[0].detach().reshape(-1, inputs[0].shape[-1])[:16].cpu()

                handles.append(module.register_forward_pre_hook(capture))

    def train_forward(value):
        shift_a, scale_a, gate_a, shift_f, scale_f, gate_f = modulation.chunk(6, dim=-1)
        normalized = block.norm1(value)
        normalized = normalized * (1 + scale_a.index_select(0, indices)) + shift_a.index_select(0, indices)
        attended = block.attn(normalized.unsqueeze(0), rope).squeeze(0)
        value = value + gate_a.index_select(0, indices) * attended
        normalized = block.norm2(value)
        normalized = normalized * (1 + scale_f.index_select(0, indices)) + shift_f.index_select(0, indices)
        return value + gate_f.index_select(0, indices) * block.ff(normalized)

    torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    # Differentiable dense training forward; no Sage/SLA in this branch.
    with torch.set_grad_enabled(backward):
        prediction = train_forward(hidden)
        loss = prediction.float().square().mean()
        if backward:
            loss.backward()
    for handle in handles:
        handle.remove()
    torch.cuda.synchronize()
    result = {
        "status": "complete",
        "scope": "one full-sequence transformer block; native-dense propagated input" if index else "one real first transformer block",
        "block_index": index,
        "backward_measured": backward,
        "shape": list(hidden.shape),
        "training_dense_forward_backward_s" if backward else "training_dense_forward_s": time.perf_counter() - started,
        "training_peak_gib": torch.cuda.max_memory_allocated() / 2**30,
        "training_loss": float(loss.detach()),
    }
    if backward:
        result["all_adapter_gradients_finite"] = all(p.grad is not None and torch.isfinite(p.grad).all() for p in block.parameters() if p.requires_grad)
        result["adapter_gradient_norm"] = sum(float(p.grad.float().square().sum()) for p in block.parameters() if p.requires_grad and p.grad is not None) ** 0.5
        assert result["all_adapter_gradients_finite"] and result["adapter_gradient_norm"] > 0
    else:
        projection_results = []
        for name, module in block.named_modules():
            if name not in projection_inputs:
                continue
            value = projection_inputs[name].to("cuda").requires_grad_(True)
            projected = module(value)
            gradient = torch.randn_like(projected)
            actual = torch.autograd.grad(projected, value, gradient)[0]
            expected = gradient.to(torch.bfloat16) @ (module.weight.float() * module.weight_scale.float()).to(torch.bfloat16)
            relative_l2 = float((actual.float() - expected.float()).norm() / expected.float().norm().clamp_min(1e-20))
            with torch.no_grad():
                production = deployment_forward(value, module.weight, module.weight_scale, module.bias, module.activation_qmax)
            item = {"projection": prefix + name.replace(".base_layer", ""), "forward_equal": torch.equal(projected, production), "grad_input_relative_l2": relative_l2}
            assert item["forward_equal"] and relative_l2 == 0 and module.weight.grad is None and module.weight_scale.grad is None
            projection_results.append(item)
            del value, projected, gradient, actual, expected, production
        assert len(projection_results) == 6
        result["projection_surrogates"] = projection_results
        result["projection_input_scope"] = "this layer's dense forward first16 rows for all six FP8 projections; not captured Sage deployment FFN activations"
    train_result = prediction.detach()
    del prediction, loss, block
    torch.cuda.empty_cache()
    pre = SimpleNamespace(rotary_emb=rope, adaln_indices=indices, sequence_parallel_state=None)
    config = dict(CONFIG, use_compile=False, cpu_offload=False, use_adaln_cache=True, use_fused_qkv=False, rms_type="sgl-kernel", attn_type="torch_sdpa")
    weights = MiniMaxH3TransformerBlockWeights(index, config)
    weights.load(dict(state))
    infer = MiniMaxH3TransformerInfer(dict(config, use_adaln_cache=False))
    infer.block_idx = index
    infer.scheduler = SimpleNamespace(step_index=0)
    with torch.no_grad():
        dense = infer.infer_block(weights, hidden, pre, modulation)
        result["training_dense_vs_inference_dense_cosine"] = cosine(train_result, dense)
        from lightx2v.common.ops.attn.dynamic_sparse_attn import DynamicSparseAttnWeight

        weights.attn.calculate = DynamicSparseAttnWeight({"sparsity_ratio": 0.9, "operator": "sage2"})
        sparse = infer.infer_block(weights, hidden, pre, modulation)
        result["inference_dense_vs_sage2_sla90_cosine"] = cosine(dense, sparse)
    result["training_dense_alignment_gt_0999"] = result["training_dense_vs_inference_dense_cosine"] > 0.999
    output.write_text(json.dumps(result, indent=2) + "\n")
    print("BLOCK_PROBE", json.dumps(result), flush=True)
    return dense.cpu(), result


def all_blocks_probe(data, output):
    """Keep one full hidden state; native dense propagates between layers."""
    results = []
    hidden = data["hidden_states"]
    for index in range(CONFIG["num_layers"]):
        current = dict(data, hidden_states=hidden)
        hidden, result = block_probe(current, output.with_name(output.stem + f"_block{index:02d}.json"), index=index, backward=False)
        results.append(result)
        torch.cuda.empty_cache()
    output.write_text(
        json.dumps(
            {
                "status": "complete",
                "scope": "50 full-sequence layerwise forward comparisons; initial real block0 capture, subsequent inputs propagated by native dense; no all50 backward claim",
                "all_training_dense_alignment_gt_0999": all(row["training_dense_alignment_gt_0999"] for row in results),
                "checked_fp8_projection_surrogates": sum(len(row["projection_surrogates"]) for row in results),
                "results": results,
            },
            indent=2,
        )
        + "\n"
    )


def fsdp_dryrun(data, args):
    import torch.distributed as dist
    from torch.distributed.device_mesh import init_device_mesh
    from torch.distributed.fsdp import MixedPrecisionPolicy, fully_shard
    from torch.distributed.tensor import DTensor

    rank = int(os.environ["RANK"])
    torch.cuda.set_device(int(os.environ["LOCAL_RANK"]))
    device = torch.device("cuda", int(os.environ["LOCAL_RANK"]))
    dist.init_process_group("nccl", timeout=datetime.timedelta(seconds=600))
    mesh = init_device_mesh("cuda", (dist.get_world_size(),))
    result = {
        "rank": rank,
        "adapter_rank": args.rank,
        "attention_only": args.attention_only,
        "num_frames": args.frames,
        "training_steps": 0,
        "dryrun_optimizer_steps": 0,
        "source": str(args.input),
        "activation_checkpointing": "every transformer block",
        "activation_cpu_offload": args.activation_cpu_offload,
        "real_input": True,
    }
    saved = None
    started = None
    phase = "setup"
    try:
        objective = torch.load(args.objective_data, map_location="cpu", weights_only=True) if args.objective_data else None
        if objective is not None:
            from lightx2v.models.networks.minimax_h3.adaln_cache import load_persistent_adaln_cache

            state = objective["student_states"][0]
            layout = objective["layout"]
            row_t = torch.full((layout["position_ids"].shape[0],), float(1 - torch.tensor(state["video_sigma"], dtype=torch.float32)))
            row_t[layout["audio_indices"]] = float(1 - torch.tensor(state["audio_sigma"], dtype=torch.float32))
            unique_t, t_indices = torch.unique(row_t, sorted=True, return_inverse=True)
            tables, norm_tables = load_persistent_adaln_cache(CONFIG, "cuda")
            key = tuple(unique_t.tolist())
            data = {
                "all_modulations": tables[key],
                "norm_out_modulation": norm_tables[key],
                "layout": layout,
                "video_latents": state["video"],
                "audio_latents": state["audio"],
                "prompt_embeds": objective["prompt_embeds"],
                "unique_timesteps": unique_t,
                "timestep_indices": t_indices,
                "num_condition_video_rows": 0,
                "num_condition_audio_rows": 0,
            }
            result["objective_scope"] = "real D1 trajectory first student state, teacher final AV x0 target, first HHHH state velocity preservation; not all trajectory states"
            result["objective_data"] = str(args.objective_data)
            result["source"] = str(args.objective_data)
        else:
            result["objective_scope"] = "explicit zero-target capacity smoke, not D1 teacher distillation"
        if "all_modulations" not in data or "norm_out_modulation" not in data:
            raise ValueError("Capture all production AdaLN tables; FP8 online AdaLN cannot substitute for deployed cached BF16 tables")
        model, metadata = create_meta_model(
            args.rank, args.attention_only, cached_modulations=[table.to(device) for table in data["all_modulations"]], norm_out_modulation=data["norm_out_modulation"].to(device)
        )
        result["frozen_adaln_scope"] = "Captured step0/time-pair only; this dry-run cannot change timesteps without replacing all tables"

        def mark_block(index):
            def mark(module, inputs):
                result["last_forward_block"] = index

            return mark

        for index, block in enumerate(model.transformer_blocks):
            block.register_forward_pre_hook(mark_block(index))
        policy = MixedPrecisionPolicy(param_dtype=None, reduce_dtype=torch.float32, cast_forward_inputs=False)
        for block in model.transformer_blocks:
            fully_shard(block, mesh=mesh, mp_policy=policy, reshard_after_forward=True)
        for block in model.token_refiner.refiner_blocks:
            fully_shard(block, mesh=mesh, mp_policy=policy, reshard_after_forward=True)
        fully_shard(model, mesh=mesh, mp_policy=policy, reshard_after_forward=True)
        phase = "loading_checkpoint_shards"
        print("FSDP_PHASE", rank, "loading_checkpoint_shards", flush=True)
        load_single_checkpoint_shards(model, device)
        print("FSDP_PHASE", rank, "checkpoint_shards_loaded", torch.cuda.memory_allocated() / 2**30, flush=True)
        result.update({key: value for key, value in metadata.items() if key != "rank"})
        result["allocated_after_load_gib"] = torch.cuda.memory_allocated() / 2**30
        # The test must cover the requested sequence, not silently resize it.
        layout = data["layout"]
        actual_video_rows = data["video_latents"].shape[0]
        result.update(input_video_rows=actual_video_rows, input_audio_rows=data["audio_latents"].shape[0], input_packed_rows=layout["position_ids"].shape[0])
        expected_video_rows = ((args.frames - 5) // 17 * 5 + 2) * 1008 + data["num_condition_video_rows"]
        if actual_video_rows != expected_video_rows:
            raise ValueError(f"Capture contains {actual_video_rows} video rows, expected {expected_video_rows} for {args.frames} frames")
        kwargs = {
            "hidden_states": data["video_latents"].unsqueeze(0).to(device),
            "audio_hidden_states": data["audio_latents"].unsqueeze(0).to(device),
            "encoder_hidden_states": data["prompt_embeds"].unsqueeze(0).to(device),
            "timestep": data["unique_timesteps"].to(device),
            "timestep_indices": data["timestep_indices"].to(device),
            **{key: layout[key].to(device) for key in ["token_tags", "position_ids", "video_indices", "audio_indices", "text_indices"]},
        }
        optimizer = FP32StateAdamW([p for p in model.parameters() if p.requires_grad], lr=0)
        before = {name: (p.to_local() if isinstance(p, DTensor) else p).detach().clone() for name, p in model.named_parameters() if p.requires_grad}
        torch.cuda.reset_peak_memory_stats()
        dist.barrier()
        started = time.perf_counter()
        loss_curve = []
        saved = {"count": 0, "bytes": 0, "dtypes": {}, "offloaded_count": 0, "offloaded_bytes": 0}

        def pack(tensor):
            if tensor.is_cuda and tensor.numel() > 1048576 and not tensor.is_leaf and tensor.dtype != torch.float8_e4m3fn:
                saved["count"] += 1
                saved["bytes"] += tensor.numel() * tensor.element_size()
                saved["dtypes"][str(tensor.dtype)] = saved["dtypes"].get(str(tensor.dtype), 0) + 1
                if args.activation_cpu_offload:
                    saved["offloaded_count"] += 1
                    saved["offloaded_bytes"] += tensor.numel() * tensor.element_size()
                    return (tensor.device, tensor.detach().cpu())
            return tensor

        def unpack(tensor):
            return tensor[1].to(tensor[0]) if isinstance(tensor, tuple) else tensor

        for iteration in range(args.steps):
            optimizer.param_groups[0]["lr"] = 0 if iteration == 0 else 1e-6
            optimizer.zero_grad(set_to_none=True)
            hooks = torch.autograd.graph.saved_tensors_hooks(pack, unpack)
            phase = f"iteration_{iteration}_forward"
            print("FSDP_PHASE", rank, iteration, "forward_start", flush=True)
            with hooks:
                prediction = model(**kwargs)
            print("FSDP_PHASE", rank, iteration, "forward_complete", torch.cuda.memory_allocated() / 2**30, flush=True)
            if objective is None:
                loss = prediction.sample.float().square().mean() + prediction.audio_sample.float().square().mean()
            else:
                video_x0 = kwargs["hidden_states"] + state["video_sigma"] * prediction.sample
                audio_x0 = kwargs["audio_hidden_states"] + state["audio_sigma"] * prediction.audio_sample
                video_loss = F.mse_loss(video_x0.float(), objective["teacher_final"]["video"].unsqueeze(0).to(device).float())
                audio_loss = F.mse_loss(audio_x0.float(), objective["teacher_final"]["audio"].unsqueeze(0).to(device).float())
                # Teacher/student state0 share the same seed and full grid.
                assert torch.equal(state["video"], objective["teacher"][0]["video"])
                assert torch.equal(state["audio"], objective["teacher"][0]["audio"])
                preserve = F.mse_loss(prediction.sample.float(), objective["teacher"][0]["video_velocity"].unsqueeze(0).to(device).float())
                preserve += F.mse_loss(prediction.audio_sample.float(), objective["teacher"][0]["audio_velocity"].unsqueeze(0).to(device).float())
                loss = video_loss + audio_loss + 0.1 * preserve
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite dry-run loss")
            phase = f"iteration_{iteration}_backward"
            loss.backward()
            print("FSDP_PHASE", rank, iteration, "backward_complete", torch.cuda.memory_allocated() / 2**30, flush=True)
            norm = sum(float((p.grad.to_local() if isinstance(p.grad, DTensor) else p.grad).float().square().sum()) for p in model.parameters() if p.grad is not None) ** 0.5
            if not math.isfinite(norm) or norm <= 0:
                raise FloatingPointError(f"invalid local gradient norm {norm}")
            if any(p.grad is not None for p in model.parameters() if not p.requires_grad):
                raise AssertionError("Frozen base received a gradient")
            phase = f"iteration_{iteration}_optimizer"
            optimizer.step()
            torch.cuda.synchronize()
            if iteration == 0:
                unchanged = all(
                    torch.equal((p.to_local() if isinstance(p, DTensor) else p).detach().view(torch.uint8), before[name].view(torch.uint8)) for name, p in model.named_parameters() if p.requires_grad
                )
                assert unchanged
                result["lr0_parameters_unchanged"] = unchanged
                result["lr0_parameter_comparison_scope"] = "all local LoRA shards bitwise; base frozen and excluded from optimizer"
            point = {"iteration": iteration, "lr": optimizer.param_groups[0]["lr"], "loss": float(loss), "grad_norm_local": norm}
            if objective is not None:
                point.update(video_x0_loss=float(video_loss), audio_x0_loss=float(audio_loss), preserve_first_hhhh_state_loss=float(preserve))
            loss_curve.append(point)
            result["dryrun_optimizer_steps"] += 1
        result.update(status="complete", forward_backward_s=time.perf_counter() - started, losses=loss_curve, saved_tensor_offload=saved)
        if args.save_adapter:
            from safetensors.torch import save_file

            adapter = {}
            for name, parameter in model.named_parameters():
                if parameter.requires_grad:
                    full = parameter.full_tensor() if isinstance(parameter, DTensor) else parameter
                    if rank == 0:
                        adapter[name] = full.detach().cpu().contiguous()
            if rank == 0:
                args.save_adapter.parent.mkdir(parents=True, exist_ok=True)
                save_file(
                    adapter, str(args.save_adapter), metadata={"format": "pt", "purpose": "G feasibility dry-run, not quality-trained repair", "alpha": str(args.rank), "lora_rank": str(args.rank)}
                )
                result["adapter_path"] = str(args.save_adapter)
                result["adapter_tensors"] = len(adapter)
    except torch.OutOfMemoryError as error:
        result.update(status="oom", error=str(error), traceback=traceback.format_exc())
    except Exception as error:
        result.update(status="failed", error=f"{type(error).__name__}: {error}", traceback=traceback.format_exc())
    finally:
        result["last_phase"] = phase
        if started is not None:
            result["elapsed_from_forward_start_s"] = time.perf_counter() - started
        if saved is not None:
            result["saved_tensor_observations"] = saved
        result["peak_allocated_gib"] = torch.cuda.max_memory_allocated() / 2**30
        result["peak_reserved_gib"] = torch.cuda.max_memory_reserved() / 2**30
        result["host_maxrss_gib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.with_name(args.output.stem + f"_rank{rank}.json").write_text(json.dumps(result, indent=2) + "\n")
        print("FSDP_DRYRUN", json.dumps(result), flush=True)
        # No barrier after asymmetric OOM; launcher timeout bounds peers.
        dist.destroy_process_group()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--mode", choices=["projection", "block", "all-blocks", "fsdp"], required=True)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rank", type=int, choices=[64, 128], default=64)
    parser.add_argument("--attention-only", action="store_true")
    parser.add_argument("--frames", type=int, choices=[124, 243], default=124)
    parser.add_argument("--steps", type=int, choices=[1, 11], default=1)
    parser.add_argument("--activation-cpu-offload", action="store_true")
    parser.add_argument("--launch-record", type=Path)
    parser.add_argument("--workload-record", type=Path)
    parser.add_argument("--save-adapter", type=Path)
    parser.add_argument("--objective-data", type=Path)
    args = parser.parse_args()
    data = torch.load(args.input, map_location="cpu", weights_only=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.mode == "projection":
        projection_inputs = torch.load(args.input.with_name(args.input.stem + "_projection_inputs.pt"), map_location="cpu", weights_only=True)
        projection_probe(data, args.output, projection_inputs)
    elif args.mode == "block":
        block_probe(data, args.output)
    elif args.mode == "all-blocks":
        all_blocks_probe(data, args.output)
    else:
        fsdp_dryrun(data, args)
    if args.workload_record and int(os.environ.get("RANK", 0)) == 0:
        torch.cuda.synchronize()
        record = json.loads(args.launch_record.read_text())
        record.update(end=time.monotonic(), scope="G real-input probe computation and explicit cleanup; interpreter teardown checked separately")
        temporary = args.workload_record.with_name(args.workload_record.name + ".tmp")
        temporary.write_text(json.dumps(record, indent=2) + "\n")
        temporary.replace(args.workload_record)
        time.sleep(4)


if __name__ == "__main__":
    main()
