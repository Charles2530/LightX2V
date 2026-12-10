"""H3 task-local fastest-stack and high-low-high request experiments."""

import argparse
import hashlib
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "experiments/h3_progressive"
HERE = Path(__file__).resolve().parent
DUAL = Path("/mnt/afs_1/charles/experiments/minimax_h3/dual_gpu_20261102")
for key, leaf in [("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TRITON_CACHE_DIR", "triton"), ("CUDA_CACHE_PATH", "cuda")]:
    os.environ.setdefault(key, str(ROOT / "runtime/h3_5090/stage3_compile" / leaf))
sys.path[:0] = [str(ROOT / "tools/h3_5090"), str(WORK / "stage5/frontier"), str(DUAL)]
from run_formal import configure_environment, install_research_patches

configure_environment()


def write(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n")
    temporary.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--sp", type=int, default=1)
    p.add_argument("--window", type=int, default=4)
    p.add_argument("--variants", nargs="+", default=["HHHH", "HHH", "HH"])
    p.add_argument("--ids", nargs="+", default=["T01_P1", "T04_TEXT", "I02_FACE", "F01_CLAP"])
    p.add_argument("--seeds", nargs="+", type=int, default=[0])
    p.add_argument("--p1-repeats", type=int, default=3)
    p.add_argument("--profile", action="store_true")
    p.add_argument("--warmup-p1-only", action="store_true")
    p.add_argument("--launch-record", type=Path, required=True)
    p.add_argument("--workload-record", type=Path, required=True)
    a = p.parse_args()
    import torch
    import torch.distributed as dist
    from loguru import logger
    from request_measurement import H3RequestObservation
    from schedule import ExactScheduler, exact_cache

    from lightx2v import LightX2VPipeline
    from lightx2v.models.networks.minimax_h3.adaln_cache import load_persistent_adaln_cache

    rank = int(os.environ.get("RANK", 0))
    a.output.mkdir(parents=True, exist_ok=True)
    config = json.loads((WORK / "stage1/baseline/config.json").read_text())
    for k in ["device_mesh", "tensor_parallel", "cfg_parallel", "pipefusion_parallel"]:
        config.pop(k, None)
    config.update(warmup=False, changing_resolution=False, cr_vae_fp8_blocks=True)
    config["parallel"]["seq_p_size"] = a.sp
    config["parallel"]["seq_p_head_parallel"] = True
    config["seq_parallel"] = a.sp > 1
    if a.sp > 1:
        from window import install

        install(a.window)
    install_research_patches(config, a.output)
    manifest = json.loads((WORK / "eval_set.json").read_text())
    items = [r for r in manifest["prompts"] if r["id"] in a.ids]
    assert len(items) == len(a.ids)
    definitions = {"HHHH": {"infer_steps": 4}, "HHH": {"infer_steps": 3}, "HH": {"infer_steps": 2}}
    if (HERE / "variants.json").exists():
        definitions.update(json.loads((HERE / "variants.json").read_text()))
    profiles = {}

    def capture(message):
        m = re.search(r"Level[12]_Log (.*?) cost ([\d.]+) seconds", message.record["message"])
        if m:
            profiles.setdefault(m[1], []).append(float(m[2]))

    logger.add(capture, level="INFO")

    class Pipeline(LightX2VPipeline):
        def __exit__(self, typ, value, tb):
            if typ is not None:
                error = "".join(traceback.format_exception(typ, value, tb))
                (a.output / f"exception_rank{rank}.txt").write_text(error)
                print(error, file=sys.stderr, flush=True)
            return super().__exit__(typ, value, tb)

    results = []
    with Pipeline(config) as pipe:
        obs = H3RequestObservation(pipe.runner)
        if rank == 0:
            write(
                a.output / "stack.json",
                dict(
                    sp=a.sp,
                    window=a.window,
                    native_rounding_corrected_swiglu_fp8=True,
                    config={k: v for k, v in pipe.config.items() if k != "device_mesh"},
                    eval_manifest_sha256=hashlib.sha256((WORK / "eval_set.json").read_bytes()).hexdigest(),
                ),
            )
        for variant in a.variants:
            d = definitions[variant]
            with pipe.config.temporarily_unlocked():
                for key in ["cr_stage5_indices", "cr_grid_rates", "cr_hlh_bump"]:
                    if key in pipe.config:
                        pipe.config.pop(key)
                pipe.config.update(d)
            if "cr_grid_rates" in d:
                from schedule_hlh import HighLowHighScheduler

                s = HighLowHighScheduler(pipe.config)
            else:
                s = ExactScheduler(pipe.config)
            pipe.runner.scheduler = s
            pipe.runner.model.set_scheduler(s)
            cache, norm = exact_cache(pipe.config, s) if "cr_stage5_indices" in d else load_persistent_adaln_cache(pipe.config, "cuda")
            pipe.runner.model.transformer_infer._adaln_cache = cache
            pipe.runner.model.transformer_infer._norm_out_cache = norm
            for item in items:
                folder = a.output / variant / item["id"]
                if all((folder / f"seed_{seed}" / "metrics.json").exists() for seed in a.seeds) and a.p1_repeats == 1:
                    continue
                inputs = dict(task=item["task"], prompt=item["prompt"], size=item["size"], num_frames=item["num_frames"])
                inputs.update({k: str(ROOT / v["path"]) for k, v in item["inputs"].items()})
                sequence = [(True, a.seeds[0])] if not a.warmup_p1_only or item["id"] == "T01_P1" else []
                sequence += [(False, seed) for seed in a.seeds]
                for warmup, seed in sequence:
                    repeats = 1 if warmup or item["id"] != "T01_P1" else a.p1_repeats
                    for repeat in range(repeats):
                        target = folder / ("warmup" if warmup else (f"seed_{seed}" if repeat == 0 else f"repeat_{repeat}_seed_{seed}"))
                        if (target / "metrics.json").exists():
                            continue
                        target.mkdir(parents=True, exist_ok=True)
                        profiles.clear()
                        obs.reset(audio=False)
                        torch.cuda.reset_peak_memory_stats()
                        dist.barrier()
                        started = time.perf_counter()
                        pipe.generate(seed=seed, save_result_path=str(target / "video.mp4"), **inputs)
                        torch.cuda.synchronize()
                        wall = time.perf_counter() - started
                        local = dict(
                            wall_s=wall,
                            profiles=dict(profiles),
                            steps=obs.export(),
                            peak_gib=torch.cuda.max_memory_allocated() / 2**30,
                            peak_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                            transitions=getattr(s, "transitions", []),
                        )
                        ranks = [None] * a.sp
                        dist.all_gather_object(ranks, local)
                        if rank == 0:
                            torch.save(dict(video=obs.finals[0].cpu(), audio=obs.finals[1].cpu()), target / "latents.pt")
                            row = dict(
                                id=item["id"],
                                seed=seed,
                                variant=variant,
                                task=item["task"],
                                categories=item["categories"],
                                frames=item["num_frames"],
                                fps=24,
                                size=item["size"],
                                sp=a.sp,
                                window=a.window if a.sp > 1 else None,
                                warmup=warmup,
                                wall_s=max(r["wall_s"] for r in ranks),
                                profiles=ranks[0]["profiles"],
                                steps=ranks[0]["steps"],
                                ranks=ranks,
                                peak_gib=[r["peak_gib"] for r in ranks],
                                resource={"protocol": "continuous_batch_watch", "boundary_checks_pass": True, "final_acceptance": "batch resource verdict required"},
                                audio_coupling=[],
                            )
                            write(target / "metrics.json", row)
                            results.append(row)
                            write(a.output / "report.json", results)
                            print("H3_REQUEST", a.sp, variant, item["id"], seed, "warmup" if warmup else repeat, row["wall_s"], flush=True)
                if a.profile and item["id"] == "T01_P1":
                    from tools.profile.capture import Capture

                    output = a.output / "profile" / variant / f"rank{rank}"
                    with Capture(
                        output,
                        enabled=True,
                        warmup=0,
                        count=1,
                        metadata={
                            "run_id": str(a.output.resolve()) + "/" + variant,
                            "rank": rank,
                            "measurement_ranks": list(range(a.sp)),
                            "identity": {
                                "target": {"name": "H3_P1_full_request", "variant": variant, "sp": a.sp, "window": a.window},
                                "input": {"prompt_sha256": hashlib.sha256(item["prompt"].encode()).hexdigest(), "seed": 0, "frames": item["num_frames"]},
                                "source": {
                                    "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                                    "config_sha256": hashlib.sha256((a.output / "stack.json").read_bytes()).hexdigest(),
                                },
                            },
                            "tp_ranks": [rank],
                            "sp_ranks": list(range(a.sp)),
                        },
                    ) as cap:
                        cap.call(lambda: pipe.generate(seed=0, save_result_path=str(folder / f"profile_rank{rank}.mp4"), **inputs))
                    torch.cuda.synchronize()
                    dist.barrier()
        obs.detach()
    torch.cuda.synchronize()
    if rank == 0:
        task = json.loads(a.launch_record.read_text())
        task.update(end=time.monotonic(), scope="pipeline closed, final CUDA sync; teardown checked separately")
        write(a.workload_record, task)
    time.sleep(4)


if __name__ == "__main__":
    main()
