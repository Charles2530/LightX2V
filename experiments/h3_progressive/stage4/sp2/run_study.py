"""Same-process SP2 singleton-vs-aggregated request trial on real H3 weights."""

import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
WORK = ROOT / "experiments/h3_progressive"
S = WORK / "stage4/sp2"
sys.path.insert(0, str(ROOT / "tools/h3_5090"))
from run_formal import configure_environment, install_research_patches

configure_environment()
from request_measurement import H3RequestObservation, boundary_verdict, query_gpu_boundary


def main():
    import torch
    import torch.distributed as dist
    import torch.nn.functional as F
    from aggregate import install

    from lightx2v import LightX2VPipeline
    from lightx2v.common.ops.attn.ulysses_attn import UlyssesAttnWeight
    from lightx2v.models.networks.minimax_h3.adaln_cache import load_persistent_adaln_cache
    from lightx2v.models.schedulers.minimax_h3.scheduler import MiniMaxH3Scheduler

    config = json.loads((WORK / "stage1/baseline/config.json").read_text())
    for k in ["device_mesh", "tensor_parallel", "cfg_parallel", "pipefusion_parallel"]:
        config.pop(k, None)
    config["parallel"]["seq_p_size"] = 2
    config["seq_parallel"] = True
    config["warmup"] = False
    manifest = json.loads((WORK / "eval_set.json").read_text())
    rank = int(os.environ["RANK"])
    S.mkdir(exist_ok=True)
    install_research_patches(config, S)
    original = UlyssesAttnWeight._apply_head_pipeline
    with LightX2VPipeline(config) as pipe:
        obs = H3RequestObservation(pipe.runner)
        pids = [None] * 2
        dist.all_gather_object(pids, os.getpid())
        refs = {}
        all_results = []
        for variant, steps, merged in [("HHHH_legacy", 4, False), ("HHHH_merged", 4, True), ("HH_legacy", 2, False), ("HH_merged", 2, True)]:
            if merged:
                install()
            else:
                UlyssesAttnWeight._apply_head_pipeline = staticmethod(original)
            with pipe.config.temporarily_unlocked():
                pipe.config["infer_steps"] = steps
            pipe.runner.scheduler = MiniMaxH3Scheduler(pipe.config)
            pipe.runner.model.set_scheduler(pipe.runner.scheduler)
            pipe.runner.model.transformer_infer._adaln_cache, pipe.runner.model.transformer_infer._norm_out_cache = load_persistent_adaln_cache(pipe.config, "cuda")
            item = manifest["prompts"][0]
            folder = S / variant
            folder.mkdir(exist_ok=True)
            inputs = {"task": "t2av", "prompt": item["prompt"], "seed": 0, "size": item["size"], "num_frames": 243}
            obs.reset()
            pipe.generate(save_result_path=str(folder / "warmup.mp4"), **inputs)
            torch.cuda.synchronize()
            dist.barrier()
            timings = []
            for repeat in range(3):
                before = query_gpu_boundary() if rank == 0 else None
                obs.reset()
                torch.cuda.reset_peak_memory_stats()
                dist.barrier()
                start = time.perf_counter()
                pipe.generate(save_result_path=str(folder / f"measured_{repeat}.mp4"), **inputs)
                torch.cuda.synchronize()
                wall = time.perf_counter() - start
                after = query_gpu_boundary() if rank == 0 else None
                local = {"wall_s": wall, "steps": obs.export(), "peak_gib": torch.cuda.max_memory_allocated() / 2**30}
                ranks = [None] * 2
                dist.all_gather_object(ranks, local)
                if rank == 0:
                    row = {"wall_s": max(x["wall_s"] for x in ranks), "ranks": ranks, "resource": boundary_verdict(before, after, set(pids))}
                    timings.append(row)
                    if repeat == 0:
                        final = tuple(x.cpu() for x in obs.finals)
                        refs[variant] = final
                        torch.save({"video": final[0], "audio": final[1]}, folder / "latents.pt")
            if rank == 0:
                result = {
                    "variant": variant,
                    "n_prompt_seed_pairs": 1,
                    "n_requests": 3,
                    "case": "P1 seed0",
                    "timings": timings,
                    "median_wall_s": sorted(r["wall_s"] for r in timings)[1],
                    "merged_wire_only": merged,
                    "logical_collective_calls_expected_per_block": 5 if merged else 113,
                    "quantization": "Original per-head pack/unpack/attention retained; payload+scale remain separate",
                }
                if merged:
                    reference = refs[variant.replace("merged", "legacy")]
                    current = refs[variant]
                    result["numerical_vs_legacy"] = {
                        k: {
                            "equal": torch.equal(current[i], reference[i]),
                            "max_abs_diff": float((current[i] - reference[i]).abs().max()),
                            "cosine": float(F.cosine_similarity(current[i].double().flatten(), reference[i].double().flatten(), dim=0)),
                        }
                        for i, k in enumerate(["video", "audio"])
                    }
                (folder / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
                all_results.append(result)
                print("SP2_WIRE", variant, result["median_wall_s"], result.get("numerical_vs_legacy"), flush=True)
        # Five distinct real prompts, one seed, merged HH; not a quality gate.
        if rank == 0:
            HH_times = []
        for item in manifest["prompts"][:5]:
            folder = S / "HH_merged_prompts" / item["id"]
            folder.mkdir(parents=True, exist_ok=True)
            inputs = {"task": "t2av", "prompt": item["prompt"], "seed": 0, "size": item["size"], "num_frames": 243}
            obs.reset()
            pipe.generate(save_result_path=str(folder / "warmup.mp4"), **inputs)
            torch.cuda.synchronize()
            dist.barrier()
            before = query_gpu_boundary() if rank == 0 else None
            obs.reset()
            started = time.perf_counter()
            pipe.generate(save_result_path=str(folder / "video.mp4"), **inputs)
            torch.cuda.synchronize()
            wall = time.perf_counter() - started
            after = query_gpu_boundary() if rank == 0 else None
            if rank == 0:
                single = torch.load(WORK / "stage3/full/HH" / item["id"] / "seed_0/latents.pt", weights_only=True, map_location="cpu")
                f = tuple(x.cpu() for x in obs.finals)
                row = {
                    "id": item["id"],
                    "seed": 0,
                    "wall_s": wall,
                    "resource": boundary_verdict(before, after, set(pids)),
                    "vs_single_hh": {
                        k: {"cosine": float(F.cosine_similarity(f[i].double().flatten(), single[k].double().flatten(), dim=0)), "equal": torch.equal(f[i], single[k])}
                        for i, k in enumerate(["video", "audio"])
                    },
                    "quality_equivalence_claimed": False,
                }
                (folder / "metrics.json").write_text(json.dumps(row, indent=2) + "\n")
                HH_times.append(row)
        obs.detach()
    UlyssesAttnWeight._apply_head_pipeline = staticmethod(original)
    if rank == 0:
        (S / "report.json").write_text(
            json.dumps({"trials": all_results, "five_prompt_hh": HH_times, "compile_counters": str(torch._dynamo.utils.counters), "default_path_modified": False}, indent=2) + "\n"
        )


if __name__ == "__main__":
    main()
