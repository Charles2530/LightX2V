#!/usr/bin/env python3
"""Run one declared MiniMax-H3 5090 configuration.

This entry point intentionally has no smoke/calibration mode.  DPCache uses
the checked-in cost table from the selected config; calibration is kept out of
the formal runner and must be performed as a separate research task.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.metadata
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
CONFIG_ROOT = ROOT / "configs" / "minimax_h3" / "5090"
MODEL_ROOT = Path("/mnt/afs_1/charles/models/MiniMax-H3-root")
INPUT_ROOT = Path("/mnt/afs_1/charles/experiments/minimax_h3/consistent_20261022/MiniMax_H3_consistent_inputs_20261022/inputs")
RESEARCH_ROOT = Path("/mnt/afs_1/charles/experiments/minimax_h3/research_20261021")


def configure_environment() -> None:
    os.environ.setdefault("RANK", "0")
    os.environ.setdefault("LOCAL_RANK", "0")
    os.environ.setdefault("WORLD_SIZE", "1")
    os.environ.setdefault("MASTER_ADDR", "127.0.0.1")
    os.environ.setdefault("MASTER_PORT", "29680")
    os.environ.setdefault("DTYPE", "BF16")
    os.environ.setdefault("SENSITIVE_LAYER_DTYPE", "FP32")
    os.environ.setdefault("PROFILING_DEBUG_LEVEL", "2")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    os.environ.setdefault("TRANSFORMERS_OFFLINE", "1")
    os.environ.setdefault("MAX_JOBS", "2")
    paths = [
        ROOT,
        RESEARCH_ROOT / "sage3_runtime",
        RESEARCH_ROOT / "flashinfer031_runtime",
        RESEARCH_ROOT / "Sparse-VideoGen",
        Path("/mnt/afs_1/charles/experiments/minimax_h3/report_20261021/runtime"),
        ROOT / "vendor",
        ROOT / "vendor" / "sparge_attn_cu130_current_stream",
        ROOT / "vendor" / "lxk_clean",
        ROOT / "tools",
        ROOT / "tools" / "h3_5090" / "patches",
    ]
    os.environ["PYTHONPATH"] = ":".join(str(p) for p in paths) + ":" + os.environ.get("PYTHONPATH", "")
    sys.path[:0] = [str(p) for p in paths]


def install_research_patches(config: dict, output_root: Path) -> None:
    if config.get("research_frontier_router"):
        from h3_frontier_routing import install

        install(config, output_root)
    if config.get("research_lightvae_decoder"):
        from h3_lightvae_patch import install

        install(config, output_root)
    if config.get("research_vision_patch_linear"):
        from h3_vision_linear_patch import install

        install(output_root)
    if config.get("research_vision_patch_linear") or config.get("attn_type") == "veda_attn":
        from h3_profile_conditioner import install

        install()


def main() -> None:
    configure_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", required=True, help="file name under configs/minimax_h3/5090")
    parser.add_argument("--task", choices=("t2av", "fl2av"), required=True)
    parser.add_argument("--prompt", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--compile-warmup", action="store_true", help="run one full-size unmeasured compile warmup before the measured request")
    args = parser.parse_args()

    config_path = (CONFIG_ROOT / args.config).resolve()
    if config_path.parent != CONFIG_ROOT or config_path.name == "manifest.json" or not config_path.is_file():
        raise FileNotFoundError(f"config must be a declared file under {CONFIG_ROOT}: {args.config}")
    config = json.loads(config_path.read_text())
    output = Path(args.output).resolve()
    output.parent.mkdir(parents=True, exist_ok=True)

    import torch
    import torch.distributed as dist
    from loguru import logger

    from lightx2v import LightX2VPipeline

    install_research_patches(config, output.parent)
    profiles: dict[str, list[float]] = {}

    def capture(message):
        match = re.search(r"Level[12]_Log (.*?) cost ([\d.]+) seconds", message.record["message"])
        if match:
            profiles.setdefault(match.group(1), []).append(float(match.group(2)))

    logger.add(capture, level="INFO")
    pipeline = LightX2VPipeline(model_path=str(MODEL_ROOT), model_cls="minimax_h3", model_variant="fl2av")
    pipeline.create_generator(config_json=str(config_path))
    torch.cuda.synchronize()
    inputs = {}
    if args.task == "fl2av":
        inputs = {"image_path": str(INPUT_ROOT / "first_frame.png"), "last_frame_path": str(INPUT_ROOT / "last_frame.png")}
    if args.compile_warmup:
        warmup_path = output.with_name(output.stem + ".compile_warmup" + output.suffix)
        pipeline.generate(task=args.task, seed=args.seed, prompt=args.prompt, save_result_path=str(warmup_path), **inputs)
        torch.cuda.synchronize()
        profiles.clear()
        torch.cuda.reset_peak_memory_stats()
    started = time.perf_counter()
    pipeline.generate(task=args.task, seed=args.seed, prompt=args.prompt, save_result_path=str(output), **inputs)
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - started
    metrics = {
        "config": str(config_path),
        "config_sha256": hashlib.sha256(config_path.read_bytes()).hexdigest(),
        "task": args.task,
        "prompt": args.prompt,
        "seed": args.seed,
        "device": args.device,
        "output": str(output),
        "wall_s": elapsed,
        "profiles": profiles,
        "dit_steps_s": profiles.get("Run Dit every step", []),
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "peak_reserved_gib": torch.cuda.max_memory_reserved() / 2**30,
        "versions": {name: importlib.metadata.version(name) for name in ("torch", "transformers", "triton", "sgl-kernel", "numpy", "av") if _has_package(name)},
    }
    (output.parent / "metrics.json").write_text(json.dumps(metrics, ensure_ascii=False, indent=2) + "\n")
    if dist.is_initialized():
        dist.destroy_process_group()


def _has_package(name: str) -> bool:
    try:
        importlib.metadata.version(name)
        return True
    except importlib.metadata.PackageNotFoundError:
        return False


if __name__ == "__main__":
    main()
