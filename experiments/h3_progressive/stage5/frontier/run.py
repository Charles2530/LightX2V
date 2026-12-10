"""Run exact-sigma stage-five candidates without changing production defaults."""

import argparse
import hashlib
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
WORK = ROOT / "experiments/h3_progressive"
HERE = Path(__file__).resolve().parent
for key, leaf in [("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TRITON_CACHE_DIR", "triton"), ("CUDA_CACHE_PATH", "cuda")]:
    os.environ.setdefault(key, str(ROOT / "runtime/h3_5090/stage3_compile" / leaf))
sys.path.insert(0, str(ROOT / "tools/h3_5090"))
from run_formal import configure_environment, install_research_patches

configure_environment()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2, default=str) + "\n")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--variants", nargs="+", required=True)
    p.add_argument("--ids", nargs="*")
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--repeats", type=int, default=1)
    p.add_argument("--launch-record", type=Path, required=True)
    p.add_argument("--workload-record", type=Path, required=True)
    p.add_argument("--capture-block", type=Path)
    p.add_argument("--capture-id", default="F01_CLAP")
    args = p.parse_args()
    import torch
    from loguru import logger
    from request_measurement import H3RequestObservation, boundary_verdict, query_gpu_boundary
    from schedule import ExactProgressiveScheduler, ExactScheduler, exact_cache

    from lightx2v import LightX2VPipeline
    from lightx2v.models.networks.minimax_h3.adaln_cache import load_persistent_adaln_cache

    definitions = json.loads((HERE / "variants.json").read_text())
    definitions.update(HHH={"infer_steps": 3}, HH={"infer_steps": 2})
    frozen_hash = hashlib.sha256((WORK / "eval_set.json").read_bytes()).hexdigest()
    assert frozen_hash == (WORK / "stage1/eval_set_sha256.txt").read_text().strip()
    items = json.loads((WORK / "eval_set.json").read_text())["prompts"]
    config = json.loads((WORK / "stage1/baseline/config.json").read_text())
    config.pop("device_mesh", None)
    config.update(changing_resolution=False, warmup=False, cr_lowres_rank0_sp=False)
    args.output.mkdir(parents=True, exist_ok=True)
    install_research_patches(config, args.output)
    profiles = {}

    def capture(message):
        match = re.search(r"Level[12]_Log (.*?) cost ([\d.]+) seconds", message.record["message"])
        if match:
            profiles.setdefault(match[1], []).append(float(match[2]))

    logger.add(capture, level="INFO")
    with LightX2VPipeline(config) as pipe:
        obs = H3RequestObservation(pipe.runner)

        def generate(item, seed, folder, variant, warmup=False):
            obs.reset(audio=True)
            profiles.clear()
            before = query_gpu_boundary()
            torch.cuda.reset_peak_memory_stats()
            inputs = dict(task=item["task"], prompt=item["prompt"], seed=seed, num_frames=item["num_frames"], size=item["size"], save_result_path=str(folder / "video.mp4"))
            inputs.update({k: str(ROOT / v["path"]) for k, v in item["inputs"].items()})
            folder.mkdir(parents=True, exist_ok=True)
            started = time.perf_counter()
            pipe.generate(**inputs)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            after = query_gpu_boundary()
            resource = boundary_verdict(before, after, {os.getpid()})
            assert resource["boundary_checks_pass"], resource
            finals = tuple(x.cpu() for x in obs.finals)
            steps = obs.export()
            torch.save({"video": finals[0], "audio": finals[1], "audio_trajectory": torch.stack(obs.audio_trajectory).cpu()}, folder / "latents.pt")
            row = dict(
                id=item["id"],
                seed=seed,
                variant=variant,
                task=item["task"],
                categories=item["categories"],
                frames=item["num_frames"],
                size=item["size"],
                warmup=warmup,
                wall_s=elapsed,
                profiles=dict(profiles),
                steps=steps,
                peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                resource=resource,
                eval_manifest_sha256=frozen_hash,
                video_sigmas=[s["video_sigma"] for s in steps] + [0],
                audio_sigmas=[s["audio_sigma"] for s in steps] + [0],
                conditioning="Original prefix and VAE conditions",
                audio_coupling=[],
            )
            if variant in ["HHHH", "HH_a"]:
                ref_path = WORK / ("stage1/baseline" if variant == "HHHH" else "stage3/full/HH") / item["id"] / f"seed_{seed}/latents.pt"
                ref = torch.load(ref_path, weights_only=True, map_location="cpu")
                row["latent_regression"] = {k: dict(equal=torch.equal(finals[i], ref[k]), max_abs_diff=float((finals[i] - ref[k]).abs().max())) for i, k in enumerate(["video", "audio"])}
                write(folder / "metrics.json", row)
                assert all(r["equal"] for r in row["latent_regression"].values()), row["latent_regression"]
            write(folder / "metrics.json", row)
            print("STAGE5", variant, item["id"], seed, "warmup" if warmup else "formal", round(elapsed, 3), flush=True)
            return row

        generate(items[0], 0, args.output / "hhhh_regression_warmup", "HHHH", True)
        generate(items[0], 0, args.output / "hhhh_regression", "HHHH")
        selected = [item for item in items if not args.ids or item["id"] in args.ids]
        keys = set().union(*(d.keys() for d in definitions.values())) | {"changing_resolution"}
        for variant in args.variants:
            d = definitions[variant]
            with pipe.config.temporarily_unlocked():
                for key in keys:
                    if key in config:
                        pipe.config[key] = config[key]
                    elif key in pipe.config:
                        pipe.config.pop(key)
                pipe.config.update(d)
                pipe.config["changing_resolution"] = "resolution_rate" in d
            cls = ExactProgressiveScheduler if "resolution_rate" in d else ExactScheduler
            scheduler = cls(pipe.config)
            pipe.runner.scheduler = scheduler
            pipe.runner.model.set_scheduler(scheduler)
            if "cr_stage5_indices" in d:
                cache, norm = exact_cache(pipe.config, scheduler)
            else:
                cache, norm = load_persistent_adaln_cache(pipe.config, "cuda")
            pipe.runner.model.transformer_infer._adaln_cache = cache
            pipe.runner.model.transformer_infer._norm_out_cache = norm
            write(args.output / variant / "config.json", {k: v for k, v in pipe.config.items() if k != "device_mesh"})
            for item in selected:
                if all((args.output / variant / item["id"] / f"seed_{seed}/metrics.json").exists() for seed in args.seeds):
                    continue
                generate(item, args.seeds[0], args.output / variant / item["id"] / "warmup", variant, True)
                for seed in args.seeds:
                    for repeat in range(args.repeats):
                        folder = args.output / variant / item["id"] / (f"seed_{seed}" if repeat == 0 else f"repeat_{repeat}_seed_{seed}")
                        if (folder / "metrics.json").exists():
                            continue
                        generate(item, seed, folder, variant)
        if args.capture_block:
            sys.path.insert(0, str(WORK / "stage5/train_prepare"))
            from capture_input import capture_first_block

            with pipe.config.temporarily_unlocked():
                for key in keys:
                    if key in config:
                        pipe.config[key] = config[key]
                    elif key in pipe.config:
                        pipe.config.pop(key)
                pipe.config.update(definitions["HH_a"], changing_resolution=False)
            scheduler = ExactScheduler(pipe.config)
            pipe.runner.scheduler = scheduler
            pipe.runner.model.set_scheduler(scheduler)
            cache, norm = exact_cache(pipe.config, scheduler)
            pipe.runner.model.transformer_infer._adaln_cache = cache
            pipe.runner.model.transformer_infer._norm_out_cache = norm
            detach = capture_first_block(pipe.runner, args.capture_block)
            try:
                item = next(row for row in items if row["id"] == args.capture_id)
                generate(item, 0, args.output / "non_timed_training_capture", "CAPTURE", True)
            finally:
                detach()
        obs.detach()
    torch.cuda.synchronize()
    write(args.output / "done.json", dict(variants=args.variants, ids=args.ids, seeds=args.seeds, repeats=args.repeats))
    task = json.loads(args.launch_record.read_text())
    task.update(end=time.monotonic(), scope="through pipeline close, saved media, final CUDA synchronization; interpreter teardown checked separately")
    write(args.workload_record, task)
    time.sleep(4)


if __name__ == "__main__":
    main()
