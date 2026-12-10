"""Paired, post-warmup H3 progressive-resolution experiments on real weights."""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

from run_formal import configure_environment, install_research_patches


def main():
    configure_environment()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-config", required=True)
    parser.add_argument("--prompt-file", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--variants", nargs="+", default=["HHHH", "LHHH075", "LLHH075", "LLHH050"])
    parser.add_argument("--task", choices=["t2av", "i2av", "fl2av"], default="t2av")
    parser.add_argument("--image")
    parser.add_argument("--last-frame")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--frames", type=int, default=243)
    parser.add_argument("--sp", type=int, choices=[1, 2], default=1)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("--repeats must be positive")
    variants = {"HHHH": None, "LHHH075": (0.75, 1), "LLHH075": (0.75, 2), "LHHH050": (0.5, 1), "LLHH050": (0.5, 2), "HHH": None, "DPCACHE3": None, "LLHH050FRESH": (0.5, 2), "LHHH075FRESH": (0.75, 1)}
    if any(name not in variants for name in args.variants):
        parser.error("Unknown variant")
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    config = json.loads(Path(args.source_config).read_text())
    # Historic configs predate the request_defaults namespace and pipeline API.
    defaults = config.setdefault("request_defaults", {})
    for key in ("num_frames", "size"):
        if key in config:
            defaults[key] = config.pop(key)
    defaults["num_frames"] = args.frames
    config.pop("task", None)
    config.pop("h3_step_update", None)  # Not consumed by the current scheduler.
    config["scheduler_type"] = "euler"
    config["warmup"] = False  # Each candidate gets its own full-trajectory warmup below.
    config["parallel"]["seq_p_size"] = args.sp
    config["seq_parallel"] = args.sp > 1
    config["video_codec_options"] = {"preset": "ultrafast", "crf": "23"}
    config["adaln_cache_dir"] = str(Path(__file__).resolve().parents[2] / "experiments/h3_progressive/adaln_cache")
    config["changing_resolution"] = False
    if int(os.environ.get("WORLD_SIZE", 1)) != args.sp:
        parser.error("--sp must match torchrun world size")
    rank = int(os.environ.get("RANK", 0))
    prompt = Path(args.prompt_file).read_text().strip()
    (output / "prompt.txt").write_text(prompt + "\n") if rank == 0 else None

    import torch
    import torch.distributed as dist
    from loguru import logger

    from lightx2v import LightX2VPipeline
    from lightx2v.models.networks.minimax_h3.adaln_cache import load_persistent_adaln_cache
    from lightx2v.models.schedulers.minimax_h3.changing_resolution import MiniMaxH3ChangingResolutionScheduler
    from lightx2v.models.schedulers.minimax_h3.scheduler import MiniMaxH3Scheduler

    install_research_patches(config, output)
    profiles = {}

    def capture(message):
        match = re.search(r"Level[12]_Log (.*?) cost ([\d.]+) seconds", message.record["message"])
        if match:
            profiles.setdefault(match.group(1), []).append(float(match.group(2)))

    logger.add(capture, level="INFO")
    inputs = {"task": args.task, "seed": args.seed, "prompt": prompt}
    if args.image:
        inputs["image_path"] = args.image
    if args.last_frame:
        inputs["last_frame_path"] = args.last_frame
    with LightX2VPipeline(config) as pipeline:
        runner = pipeline.runner
        model = runner.model
        for variant in args.variants:
            run_dir = output / variant
            run_dir.mkdir(exist_ok=True)
            if (run_dir / "metrics.json").exists():
                raise FileExistsError(f"Refusing to overwrite a completed experiment: {run_dir}")
            pair = variants[variant]
            with runner.config.temporarily_unlocked():
                runner.config["changing_resolution"] = pair is not None
                runner.config["cr_lowres_noise"] = "fresh" if variant.endswith("FRESH") else "pooled"
                runner.config["infer_steps"] = 3 if variant == "HHH" else 4
                if pair:
                    runner.config["resolution_rate"] = [pair[0]]
                    runner.config["changing_resolution_steps"] = [pair[1]]
            scheduler_cls = MiniMaxH3ChangingResolutionScheduler if pair else MiniMaxH3Scheduler
            runner.scheduler = scheduler_cls(runner.config)
            model.set_scheduler(runner.scheduler)
            model.transformer_infer._adaln_cache, model.transformer_infer._norm_out_cache = load_persistent_adaln_cache(runner.config, "cuda")
            if rank == 0:
                serializable = {k: v for k, v in runner.config.items() if k != "device_mesh"}
                (run_dir / "config.json").write_text(json.dumps(serializable, indent=2, default=str) + "\n")
            geometry = []
            original_pre = runner.scheduler.step_pre

            def step_pre(step_index, **kwargs):
                original_pre(step_index, **kwargs)
                s = runner.scheduler
                layout = s.layout_cpu
                geometry.append(
                    {
                        "step": step_index,
                        "latent_hw": [s.latent_height, s.latent_width],
                        "conditioner_prefix_rows": layout.text_indices.numel(),
                        "prefix_text_tag_rows": int((layout.token_tags[layout.text_indices] == 1).sum()),
                        "prefix_video_tag_rows": int((layout.token_tags[layout.text_indices] == 0).sum()),
                        "prefix_audio_tag_rows": int((layout.token_tags[layout.text_indices] == 2).sum()),
                        "condition_video_rows": layout.num_condition_video_rows,
                        "audio_rows": layout.audio_indices.numel(),
                        "target_video_rows": s.video_latents.shape[0] - layout.num_condition_video_rows,
                        "packed_rows": layout.sequence_length,
                        "video_sigma": float(s.video_sigmas[step_index]),
                        "audio_sigma": float(s.audio_sigmas[step_index]),
                    }
                )

            runner.scheduler.step_pre = step_pre
            if variant == "DPCACHE3":
                from lightx2v.models.networks.minimax_h3.infer.feature_caching.dpcache.transformer_infer import MiniMaxH3OffloadTransformerInferDPCaching

                def set_cache(calibrating):
                    with runner.config.temporarily_unlocked():
                        runner.config.update(
                            {
                                "feature_caching": "DPCache",
                                "dpcache_calibration": calibrating,
                                "dpcache_order": 1,
                                "dpcache_samples": 32768,
                                "dpcache_first_steps": 3,
                                "dpcache_last_steps": 0,
                                "dpcache_budget": 3,
                                "dpcache_cost_path": str(run_dir / "calibrated_cost.npz"),
                            }
                        )
                    model.transformer_infer = MiniMaxH3OffloadTransformerInferDPCaching(runner.config)
                    model._init_offload_manager()
                    model.set_scheduler(runner.scheduler)

                set_cache(True)
                pipeline.generate(save_result_path=str(run_dir / "calibration.mp4"), **inputs)
                set_cache(False)
                if rank == 0:
                    (run_dir / "cache_selected.json").write_text(json.dumps(model.transformer_infer.selected))
                    (run_dir / "config.json").write_text(json.dumps({k: v for k, v in runner.config.items() if k != "device_mesh"}, indent=2, default=str) + "\n")
            pipeline.generate(save_result_path=str(run_dir / "warmup.mp4"), **inputs)
            torch.cuda.synchronize()
            dist.barrier()
            measurements = []
            for repeat in range(args.repeats):
                geometry.clear()
                profiles.clear()
                torch.cuda.reset_peak_memory_stats()
                dist.barrier()
                started = time.perf_counter()
                video_path = run_dir / f"measured_{repeat}.mp4"
                pipeline.generate(save_result_path=str(video_path), **inputs)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - started
                local = {"wall_s": elapsed, "profiles": dict(profiles), "steps": list(geometry), "peak_gib": torch.cuda.max_memory_allocated() / 2**30}
                ranks = [None] * args.sp
                dist.all_gather_object(ranks, local)
                measurements.append({"wall_s": max(x["wall_s"] for x in ranks), "ranks": ranks, "video": str(video_path)})
                if rank == 0:
                    (run_dir / "progress.json").write_text(json.dumps(measurements, indent=2) + "\n")
            if rank == 0:
                result = {
                    "variant": variant,
                    "seed": args.seed,
                    "task": args.task,
                    "measurements": measurements,
                    "mean_wall_s": sum(x["wall_s"] for x in measurements) / len(measurements),
                    "torch": torch.__version__,
                    "command": sys.argv,
                }
                (run_dir / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
                print("RESULT", variant, result["mean_wall_s"], flush=True)


if __name__ == "__main__":
    main()
