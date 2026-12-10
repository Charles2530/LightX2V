"""Measure one inference-only ablation after a full-shape warmup request."""

import argparse
import hashlib
import importlib.metadata
import json
import re
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--task", choices=("fl2av", "t2av"), default="fl2av")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("--prompt-file", type=Path)
    parser.add_argument("--first-frame", type=Path)
    parser.add_argument("--last-frame", type=Path)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--skip-full-shape-warmup", action="store_true")
    parser.add_argument("--capture-attention-dir", type=Path)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    source = args.config
    config = json.loads(source.read_text())
    assert config["parallel"]["seq_p_size"] == 1
    config_path = out / "config.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    prompt_source = args.prompt_file or root / "prompt_h3.txt"
    prompt = next(line.strip() for line in prompt_source.read_text().splitlines() if line.strip())
    (out / "prompt.txt").write_text(prompt + "\n")
    first_frame = args.first_frame or root / "assets/inputs/imgs/flf2v_input_first_frame-fs8.png"
    last_frame = args.last_frame or root / "assets/inputs/imgs/flf2v_input_last_frame-fs8.png"
    input_manifest = {"prompt_source": str(prompt_source.resolve()), "seed": args.seed, "task": args.task}
    if args.task == "fl2av":
        for name, path in (("first_frame", first_frame), ("last_frame", last_frame)):
            input_manifest[name] = {"path": str(path.resolve()), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    (out / "inputs.json").write_text(json.dumps(input_manifest, indent=2) + "\n")

    import torch
    import torch.distributed as dist
    from loguru import logger

    from lightx2v import LightX2VPipeline

    if config.get("research_frontier_router"):
        from h3_frontier_routing import install as install_frontier_router

        install_frontier_router(config, out)
    if config.get("research_lightvae_decoder"):
        from h3_lightvae_patch import install as install_lightvae

        install_lightvae(config, out)
    if args.capture_attention_dir or args.label == "dit_eager":
        from h3_capture_attention import install

        install(args.capture_attention_dir or "/mnt/afs_1/charles/experiments/minimax_h3/research_20261021/attention_capture")
    if config.get("research_vision_patch_linear", False):
        from h3_vision_linear_patch import install as install_vision_patch

        install_vision_patch(out)
    if args.label in ("text_model_offload", "steps3", "vae_sage3", "vae_sage3_enabled", "sparse90_vae_sage3", "dit_sage3_dense") or config.get("research_vision_patch_linear", False):
        from h3_profile_conditioner import install as install_conditioner_profile

        install_conditioner_profile()

    profiles = {}

    def capture(message):
        match = re.search(r"Level[12]_Log (.*?) cost ([\d.]+) seconds", message.record["message"])
        if match:
            profiles.setdefault(match[1], []).append(float(match[2]))

    logger.add(capture, level="INFO")
    result = {
        "label": args.label,
        "task": args.task,
        "sparsity": config.get("dynamic_sparse_attn_setting", {}).get("sparsity_ratio"),
        "seed": args.seed,
        "inputs": input_manifest,
        "full_shape_warmup": not args.skip_full_shape_warmup,
        "prompt": prompt,
        "gpu": torch.cuda.get_device_name(0),
        "torch": torch.__version__,
        "cuda": torch.version.cuda,
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "versions": {},
        "requests": [],
    }
    for name in ("transformers", "triton", "sgl-kernel", "sageattention", "numpy", "av"):
        try:
            result["versions"][name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            result["versions"][name] = None

    def save():
        (out / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")

    try:
        # A changed schedule needs its own inference AdaLN cache. This only
        # evaluates existing weights; no training or checkpoint mutation occurs.
        import sys

        sys.path.insert(0, str(root / "tools/cache_minimax_h3_adaln"))
        from builder import build_persistent_adaln_cache

        from lightx2v.models.networks.minimax_h3.adaln_cache import _build_spec, _cache_path, _validate_cache
        from lightx2v.utils.set_config import build_startup_config

        cache_config = build_startup_config(
            {"model_cls": "minimax_h3", "task": None, "model_variant": "fl2av", "model_path": "/mnt/afs_1/charles/models/MiniMax-H3-root", "config_json": str(config_path)}
        )
        cache_started = time.perf_counter()
        cache_path = _cache_path(cache_config)
        if not _validate_cache(cache_path, _build_spec(cache_config)):
            build_persistent_adaln_cache(cache_config)
        result["cache_prepare_s"] = time.perf_counter() - cache_started
        result["cache_path"] = str(cache_path)
        profiles.clear()
        started = time.perf_counter()
        pipe = LightX2VPipeline(model_path="/mnt/afs_1/charles/models/MiniMax-H3-root", model_cls="minimax_h3", model_variant="fl2av")
        pipe.create_generator(config_json=str(config_path))
        torch.cuda.synchronize()
        result["startup_with_config_warmup_s"] = time.perf_counter() - started
        result["startup_profiles"] = dict(profiles)
        save()
        phases = [] if args.skip_full_shape_warmup else [("full_shape_warmup", False)]
        phases += [(f"measured_{i + 1}", True) for i in range(args.repeats)]
        for phase, measured in phases:
            # Native startup warmup uses shorter shapes. Discard a complete
            # request of the real shape before collecting steady timings.
            path = out / f"{phase}_seed{args.seed}.mp4"
            profiles.clear()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            print(f"BENCH_BEGIN {phase}", flush=True)
            inputs = {} if args.task == "t2av" else {"image_path": str(first_frame), "last_frame_path": str(last_frame)}
            pipe.generate(task=args.task, seed=args.seed, prompt=prompt, save_result_path=str(path), **inputs)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            step_times = profiles.get("Run Dit every step", [])
            assert len(step_times) == config["infer_steps"], step_times
            pipeline_times = profiles.get("RUN pipeline", [])
            save_times = profiles.get("Save Audio-Video Output", [])
            row = {
                "phase": phase,
                "measured": measured,
                "seed": args.seed,
                "output": str(path),
                "wall_s": elapsed,
                "dit_steps_s": step_times,
                "dit_sum_s": sum(step_times),
                "profiles": dict(profiles),
                "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
            }
            if pipeline_times and save_times:
                row["pipeline_minus_save_s"] = pipeline_times[-1] - save_times[-1]
            result["requests"].append(row)
            save()
            print(f"BENCH_END {phase} wall_s={elapsed:.6f} dit_sum_s={sum(step_times):.6f}", flush=True)
        result["status"] = "complete"
        save()
    except BaseException as exc:
        result["status"] = "failed"
        result["error"] = f"{type(exc).__name__}: {exc}"
        save()
        raise
    finally:
        if dist.is_initialized():
            dist.destroy_process_group()


if __name__ == "__main__":
    main()
