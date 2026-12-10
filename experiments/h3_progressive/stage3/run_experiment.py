"""Serial stage-3 real-model experiments with frozen inputs and resumable outputs."""

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "experiments/h3_progressive"
STAGE = WORK / "stage3"
for key, leaf in [("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TRITON_CACHE_DIR", "triton"), ("CUDA_CACHE_PATH", "cuda")]:
    location = ROOT / "runtime/h3_5090/stage3_compile" / leaf
    location.mkdir(parents=True, exist_ok=True)
    os.environ.setdefault(key, str(location))
sys.path.insert(0, str(ROOT / "tools/h3_5090"))
from run_formal import configure_environment, install_research_patches

configure_environment()
from request_measurement import H3RequestObservation, boundary_verdict, query_gpu_boundary


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, indent=2, ensure_ascii=False, default=str) + "\n")
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--variants", nargs="+", required=True)
    p.add_argument("--ids", nargs="*")
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--max-samples", type=int, default=1000)
    p.add_argument("--skip-regression", action="store_true", help="Only for already verified diagnostics; never omit HHHH for a new code version")
    p.add_argument("--definitions", type=Path, default=STAGE / "variants.json")
    args = p.parse_args()
    import torch
    from loguru import logger

    from lightx2v import LightX2VPipeline
    from lightx2v.models.networks.minimax_h3.adaln_cache import _validate_cache, load_persistent_adaln_cache, resolve_adaln_cache
    from lightx2v.models.schedulers.minimax_h3.scheduler import MiniMaxH3Scheduler
    from lightx2v.models.schedulers.minimax_h3.staged_resolution import MiniMaxH3StagedResolutionScheduler
    from lightx2v.utils.set_config import build_startup_config

    sys.path.insert(0, str(ROOT / "tools/cache_minimax_h3_adaln"))
    from builder import build_persistent_adaln_cache

    definitions = json.loads(args.definitions.read_text())
    manifest = json.loads((WORK / "eval_set.json").read_text())
    args.output.mkdir(parents=True, exist_ok=True)
    frozen_hash = hashlib.sha256((WORK / "eval_set.json").read_bytes()).hexdigest()
    assert frozen_hash == (WORK / "stage1/eval_set_sha256.txt").read_text().strip()
    config = json.loads((WORK / "stage1/baseline/config.json").read_text())
    config.pop("device_mesh", None)
    config["changing_resolution"] = False
    config["warmup"] = False
    config["cr_lowres_rank0_sp"] = False
    for count in sorted({definitions[v]["infer_steps"] for v in args.variants}):
        c = {**config, "infer_steps": count}
        resolved = build_startup_config(c, configure_runtime=False)
        cache, spec = resolve_adaln_cache(resolved)
        if not _validate_cache(cache, spec):
            build_persistent_adaln_cache(resolved)
    install_research_patches(config, args.output)
    profiles = {}

    def capture(message):
        match = re.search(r"Level[12]_Log (.*?) cost ([\d.]+) seconds", message.record["message"])
        if match:
            profiles.setdefault(match[1], []).append(float(match[2]))

    logger.add(capture, level="INFO")
    item_list = [item for item in manifest["prompts"] if not args.ids or item["id"] in args.ids]
    consumed = 0
    with LightX2VPipeline(config) as pipe:
        observer = H3RequestObservation(pipe.runner)

        def generate(item, seed, folder, variant, warmup=False):
            before = query_gpu_boundary()
            if any(x["pid"] != os.getpid() for gpu in before.get("devices", []) for x in gpu["processes"]):
                write(folder / "resource_abort.json", before)
                raise RuntimeError("Other GPU process at request boundary")
            scheduler = pipe.runner.scheduler
            if scheduler.config.get("cr_audio_mode") == "replay":
                reference = torch.load(WORK / "stage1/baseline" / item["id"] / f"seed_{seed}" / "latents.pt", weights_only=True, map_location="cpu")
                scheduler.cr_audio_replay = reference["audio_trajectory"]
            observer.reset(audio=True)
            profiles.clear()
            torch.cuda.reset_peak_memory_stats()
            folder.mkdir(parents=True, exist_ok=True)
            inputs = {"task": item["task"], "prompt": item["prompt"], "seed": seed, "num_frames": item["num_frames"], "size": item["size"], "save_result_path": str(folder / "video.mp4")}
            inputs.update({k: str(ROOT / v["path"]) for k, v in item["inputs"].items()})
            started = time.perf_counter()
            pipe.generate(**inputs)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            after = query_gpu_boundary()
            steps = observer.export()
            finals = tuple(x.cpu() for x in observer.finals)
            trajectory = torch.stack(observer.audio_trajectory).cpu()
            latent = {"video": finals[0], "audio": finals[1], "audio_trajectory": trajectory}
            torch.save(latent, folder / "latents.pt")
            ref = torch.load(WORK / "stage1/baseline" / item["id"] / f"seed_{seed}" / "latents.pt", weights_only=True, map_location="cpu")
            coupling = []
            baseline_sigmas = json.loads((WORK / "stage1/baseline" / item["id"] / f"seed_{seed}" / "metrics.json").read_text())["steps"]
            for index, current in enumerate(trajectory):
                if len(trajectory) == 5:
                    j = index
                    alignment = "same four-step index"
                else:
                    sigma = steps[index]["audio_sigma"] if index < len(steps) else 0
                    j = min(range(5), key=lambda k: abs((baseline_sigmas[k]["audio_sigma"] if k < 4 else 0) - sigma))
                    alignment = "nearest baseline sigma; not identical sampling grid"
                target = ref["audio_trajectory"][j]
                a = current.double().flatten()
                b = target.double().flatten()
                coupling.append(
                    {
                        "state_index": index,
                        "baseline_index": j,
                        "alignment": alignment,
                        "rms_difference": float((a - b).square().mean().sqrt()),
                        "rms_ratio": float(a.square().mean().sqrt() / b.square().mean().sqrt().clamp_min(1e-12)),
                        "cosine": float(torch.nn.functional.cosine_similarity(a, b, dim=0)),
                    }
                )
            row = {
                "id": item["id"],
                "seed": seed,
                "variant": variant,
                "task": item["task"],
                "categories": item["categories"],
                "frames": item["num_frames"],
                "size": item["size"],
                "warmup": warmup,
                "wall_s": elapsed,
                "profiles": dict(profiles),
                "steps": steps,
                "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
                "resource_before": before,
                "resource_after": after,
                "resource": boundary_verdict(before, after, {os.getpid()}),
                "audio_coupling": coupling,
                "eval_manifest_sha256": frozen_hash,
                "video_sigmas": [step["video_sigma"] for step in steps] + [0.0],
                "audio_sigmas": [step["audio_sigma"] for step in steps] + [0.0],
                "conditioning": "Qwen prefix unchanged; VAE condition handling per config",
                "latent_capture_in_request": True,
            }
            if variant == "HHHH":
                row["latent_regression"] = {k: {"equal": torch.equal(finals[i], ref[k]), "max_abs_diff": float((finals[i] - ref[k]).abs().max())} for i, k in enumerate(["video", "audio"])}
                if not all(v["equal"] for v in row["latent_regression"].values()):
                    write(folder / "metrics.json", row)
                    raise RuntimeError("HHHH invariance failed against frozen baseline")
            write(folder / "metrics.json", row)
            observer.reset()
            print("STAGE3", variant, item["id"], seed, round(elapsed, 3), row["resource"], flush=True)
            return row

        # Every new code version must show a real same-seed HHHH invariant request.
        if not args.skip_regression and not (args.output / "hhhh_regression/metrics.json").exists():
            first = manifest["prompts"][0]
            generate(first, 0, args.output / "hhhh_regression_warmup", "HHHH", True)
            generate(first, 0, args.output / "hhhh_regression", "HHHH")
        keys = {
            "infer_steps",
            "resolution_rate",
            "changing_resolution_steps",
            "cr_intermediate_rate",
            "cr_lowres_noise",
            "cr_sigma_bump",
            "cr_upsample_mode",
            "cr_upsample_blur",
            "cr_keep_full_condition",
            "cr_audio_mode",
            "use_adaln_cache",
            "cr_extended_adaln_cache",
        }
        keys |= {key for row in definitions.values() for key in row if key.startswith("cr_")}
        for variant in args.variants:
            definition = definitions[variant]
            progressive = "resolution_rate" in definition
            with pipe.config.temporarily_unlocked():
                for key in keys:
                    if key in config:
                        pipe.config[key] = config[key]
                    elif key in pipe.config:
                        pipe.config.pop(key)
                pipe.config.update(definition)
                pipe.config["changing_resolution"] = progressive
            cls = MiniMaxH3StagedResolutionScheduler if progressive else MiniMaxH3Scheduler
            if definition.get("cr_stage4_control"):
                sys.path.insert(0, str(WORK / "stage4"))
                from control_scheduler import SignalControlScheduler, SuffixControlScheduler

                cls = SuffixControlScheduler if definition.get("cr_suffix_only") else SignalControlScheduler
            scheduler = cls(pipe.config)
            pipe.runner.scheduler = scheduler
            pipe.runner.model.set_scheduler(scheduler)
            if pipe.config.get("use_adaln_cache", False):
                if definition.get("cr_extended_adaln_cache"):
                    if definition.get("cr_stage4_control"):
                        sys.path.insert(0, str(WORK / "stage4"))
                        from control_cache import ensure
                    else:
                        from extended_cache import ensure
                    extra_cache, extra_norm = ensure(pipe.config, definition)
                    pipe.runner.model.transformer_infer._adaln_cache, pipe.runner.model.transformer_infer._norm_out_cache = extra_cache, extra_norm
                else:
                    pipe.runner.model.transformer_infer._adaln_cache, pipe.runner.model.transformer_infer._norm_out_cache = load_persistent_adaln_cache(pipe.config, "cuda")
            write(args.output / variant / "config.json", {k: v for k, v in pipe.config.items() if k != "device_mesh"})
            write(
                args.output / variant / "source_identity.json",
                {
                    "runner": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                    "scheduler": hashlib.sha256((ROOT / "lightx2v/models/schedulers/minimax_h3/staged_resolution.py").read_bytes()).hexdigest(),
                    "eval_set": frozen_hash,
                    "compile_cache": {k: os.environ.get(k) for k in ("TORCHINDUCTOR_CACHE_DIR", "TRITON_CACHE_DIR", "CUDA_CACHE_PATH")},
                },
            )
            for item in item_list:
                if all((args.output / variant / item["id"] / f"seed_{seed}/metrics.json").exists() for seed in args.seeds):
                    continue
                generate(item, args.seeds[0], args.output / variant / item["id"] / "warmup", variant, True)
                for seed in args.seeds:
                    folder = args.output / variant / item["id"] / f"seed_{seed}"
                    if (folder / "metrics.json").exists():
                        continue
                    generate(item, seed, folder, variant)
                    consumed += 1
                    if consumed >= args.max_samples:
                        observer.detach()
                        write(args.output / "batch_exit.json", {"reason": "sample_limit", "completed_this_batch": consumed})
                        return
        observer.detach()
    write(args.output / "done.json", {"exit": "complete", "variants": args.variants, "ids": args.ids, "seeds": args.seeds})


if __name__ == "__main__":
    main()
