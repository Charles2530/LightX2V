"""Same-process paired full-request SP2/local-low experiment, profiler disabled."""

import argparse
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "experiments/h3_progressive"
sys.path.insert(0, str(ROOT / "tools/h3_5090"))
from run_formal import configure_environment, install_research_patches

configure_environment()
from request_measurement import H3RequestObservation, boundary_verdict, query_gpu_boundary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F

    from lightx2v import LightX2VPipeline
    from lightx2v.models.schedulers.minimax_h3.changing_resolution import MiniMaxH3ChangingResolutionScheduler
    from lightx2v.models.schedulers.minimax_h3.scheduler import MiniMaxH3Scheduler

    config = json.loads((WORK / "P1/HHHH/config.json").read_text())
    for k in ["device_mesh", "tensor_parallel", "cfg_parallel", "pipefusion_parallel"]:
        config.pop(k, None)
    config["parallel"]["seq_p_size"] = 2
    config["seq_parallel"] = True
    config["warmup"] = False
    rank = int(os.environ["RANK"])
    item = json.loads((WORK / "eval_set.json").read_text())["prompts"][0]
    install_research_patches(config, root)
    with LightX2VPipeline(config) as pipe:
        obs = H3RequestObservation(pipe.runner)
        pids = [None] * 2
        dist.all_gather_object(pids, os.getpid())
        references = {}
        for name, progressive, local in [("HHHH", False, False), ("HHHH_rank0flag", False, True), ("LLHH050", True, False), ("LLHH050_rank0", True, True)]:
            folder = root / name
            folder.mkdir(exist_ok=True)
            with pipe.config.temporarily_unlocked():
                pipe.config.update({"changing_resolution": progressive, "cr_lowres_rank0_sp": local, "resolution_rate": [0.5], "changing_resolution_steps": [2]})
            scheduler = (MiniMaxH3ChangingResolutionScheduler if progressive else MiniMaxH3Scheduler)(pipe.config)
            pipe.runner.scheduler = scheduler
            pipe.runner.model.set_scheduler(scheduler)
            inputs = {"task": "t2av", "prompt": item["prompt"], "seed": 0, "num_frames": 243, "size": item["size"]}
            obs.reset()
            pipe.generate(save_result_path=str(folder / "warmup.mp4"), **inputs)
            torch.cuda.synchronize()
            dist.barrier()
            measurements = []
            for repeat in range(3):
                before = query_gpu_boundary() if rank == 0 else None
                if rank == 0 and any(p["pid"] not in pids for gpu in before.get("devices", []) for p in gpu["processes"]):
                    raise RuntimeError("Foreign GPU process")
                obs.reset(audio=True)
                torch.cuda.reset_peak_memory_stats()
                dist.barrier()
                started = time.perf_counter()
                pipe.generate(save_result_path=str(folder / f"measured_{repeat}.mp4"), **inputs)
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - started
                after = query_gpu_boundary() if rank == 0 else None
                result = {"wall_s": elapsed, "steps": obs.export(), "peak_gib": torch.cuda.max_memory_allocated() / 2**30}
                all_ranks = [None] * 2
                dist.all_gather_object(all_ranks, result)
                finals = tuple(x.cpu() for x in obs.finals)
                if repeat == 0:
                    gathered = [None] * 2
                    dist.all_gather_object(gathered, finals)
                    same = {
                        key: {"max_abs_diff": float((gathered[0][i] - gathered[1][i]).abs().max()), "equal": torch.equal(gathered[0][i], gathered[1][i])} for i, key in enumerate(["video", "audio"])
                    }
                    if not all(v["equal"] for v in same.values()):
                        raise RuntimeError("Rank-zero synchronized predictions diverged across ranks")
                    references[name] = finals
                    if rank == 0:
                        torch.save({"video": finals[0], "audio": finals[1]}, folder / "latents.pt")
                if rank == 0:
                    measurements.append({"wall_s": max(r["wall_s"] for r in all_ranks), "ranks": all_ranks, "resource": boundary_verdict(before, after, set(pids))})
            if rank == 0:
                row = {
                    "case": "T01_P1",
                    "seed": 0,
                    "n_prompt_seed_pairs": 1,
                    "n_requests": 3,
                    "variant": name,
                    "measurements": measurements,
                    "median_wall_s": sorted(x["wall_s"] for x in measurements)[1],
                    "rank_replicas": same,
                }
                compare = "HHHH" if name == "HHHH_rank0flag" else "LLHH050" if name == "LLHH050_rank0" else None
                if compare:
                    row["numerical_vs_reference"] = {
                        key: {
                            "max_abs_diff": float((finals[i] - references[compare][i]).abs().max()),
                            "cosine": float(F.cosine_similarity(finals[i].flatten().double(), references[compare][i].flatten().double(), dim=0)),
                            "equal": torch.equal(finals[i], references[compare][i]),
                        }
                        for i, key in enumerate(["video", "audio"])
                    }
                    if name == "HHHH_rank0flag" and not all(v["equal"] for v in row["numerical_vs_reference"].values()):
                        raise RuntimeError("HHHH changed")
                (folder / "metrics.json").write_text(json.dumps(row, indent=2) + "\n")
                print("PAIRED_SP", name, row["median_wall_s"], flush=True)
            obs.reset()
        obs.detach()
    if rank == 0:
        (root / "done.json").write_text('{"exit":"complete"}\n')


if __name__ == "__main__":
    main()
