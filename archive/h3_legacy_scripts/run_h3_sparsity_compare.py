"""Measure one SLA sparsity setting after a full-shape warmup request."""

import argparse
import hashlib
import importlib.metadata
import json
import re
import time
from pathlib import Path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sparsity", type=float, choices=(0.85, 0.90), required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    root = Path(__file__).resolve().parent
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=False)
    source = root / "configs/minimax_h3/dmd/minimax_h3_fp8_4step_5090_vae_fp8_sla_single.json"
    config = json.loads(source.read_text())
    assert config["parallel"]["seq_p_size"] == 1
    config["dynamic_sparse_attn_setting"]["sparsity_ratio"] = args.sparsity
    config_path = out / "config.json"
    config_path.write_text(json.dumps(config, indent=2) + "\n")
    prompt = next(line.strip() for line in (root / "prompt_h3.txt").read_text().splitlines() if line.strip())
    (out / "prompt.txt").write_text(prompt + "\n")

    import torch
    import torch.distributed as dist
    from loguru import logger

    from lightx2v import LightX2VPipeline

    profiles = {}

    def capture(message):
        match = re.search(r"Level[12]_Log (.*?) cost ([\d.]+) seconds", message.record["message"])
        if match:
            profiles.setdefault(match[1], []).append(float(match[2]))

    logger.add(capture, level="INFO")
    result = {
        "sparsity": args.sparsity,
        "seed": 42,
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
        started = time.perf_counter()
        pipe = LightX2VPipeline(model_path="/mnt/afs_1/charles/models/MiniMax-H3-root", model_cls="minimax_h3", model_variant="fl2av")
        pipe.create_generator(config_json=str(config_path))
        torch.cuda.synchronize()
        result["startup_with_config_warmup_s"] = time.perf_counter() - started
        result["startup_profiles"] = dict(profiles)
        save()
        for index in range(args.repeats + 1):
            # Native startup warmup uses shorter shapes. Discard a complete
            # request of the real shape before collecting steady timings.
            phase = "full_shape_warmup" if index == 0 else f"measured_{index}"
            path = out / f"{phase}_seed42.mp4"
            profiles.clear()
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            print(f"BENCH_BEGIN {phase}", flush=True)
            pipe.generate(
                task="fl2av",
                seed=42,
                prompt=prompt,
                image_path=str(root / "assets/inputs/imgs/flf2v_input_first_frame-fs8.png"),
                last_frame_path=str(root / "assets/inputs/imgs/flf2v_input_last_frame-fs8.png"),
                save_result_path=str(path),
            )
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            step_times = profiles.get("Run Dit every step", [])
            assert len(step_times) == 4, step_times
            pipeline_times = profiles.get("RUN pipeline", [])
            save_times = profiles.get("Save Audio-Video Output", [])
            row = {
                "phase": phase,
                "measured": index > 0,
                "seed": 42,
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
