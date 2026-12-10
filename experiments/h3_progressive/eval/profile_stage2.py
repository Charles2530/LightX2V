"""Real H3 low/high step timelines; no synthetic layer replay."""

import argparse
import hashlib
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "experiments/h3_progressive"
sys.path.insert(0, str(ROOT / "tools/h3_5090"))
from run_formal import configure_environment, install_research_patches

configure_environment()
from request_measurement import H3RequestObservation, boundary_verdict, query_gpu_boundary


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--sp", type=int, choices=[1, 2], required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--shapes", action="store_true")
    p.add_argument("--both", action="store_true", help="Clean and shape-debug captures in the same model process")
    args = p.parse_args()
    import torch
    import torch.distributed as dist

    from lightx2v import LightX2VPipeline
    from tools.profile.capture import Capture

    root = Path(args.output).resolve()
    root.mkdir(parents=True, exist_ok=True)
    config = json.loads((WORK / "P1/HHHH/config.json").read_text())
    for key in ["device_mesh", "tensor_parallel", "cfg_parallel", "pipefusion_parallel"]:
        config.pop(key, None)
    config.update(changing_resolution=True, resolution_rate=[0.5], changing_resolution_steps=[2], warmup=False, seq_parallel=args.sp > 1)
    config["parallel"]["seq_p_size"] = args.sp
    rank = int(os.environ.get("RANK", 0))
    item = json.loads((WORK / "eval_set.json").read_text())["prompts"][0]
    install_research_patches(config, root)
    with LightX2VPipeline(config) as pipe:
        runner = pipe.runner
        obs = H3RequestObservation(runner)
        pid = os.getpid()
        pids = [None] * args.sp
        dist.all_gather_object(pids, pid)
        original = runner.model.infer

        def marked(inputs):
            step = runner.scheduler.step_index
            stage = "low" if step < 2 else "high"
            with torch.profiler.record_function(f"h3.step_{step}.{stage}"):
                return original(inputs)

        runner.model.infer = marked
        inputs = {"task": "t2av", "prompt": item["prompt"], "seed": 0, "size": item["size"], "num_frames": 243}
        pipe.generate(save_result_path=str(root / "model_warmup.mp4"), **inputs)
        torch.cuda.synchronize()
        dist.barrier()
        original_segment = runner.run_segment
        for shape_mode in [False, True] if args.both else [args.shapes]:
            capture_root = root / ("shapes" if shape_mode else "clean") if args.both else root
            capture_root.mkdir(exist_ok=True)
            capture = Capture(
                capture_root / f"rank_{rank}",
                enabled=True,
                warmup=1,
                count=1,
                record_shapes=shape_mode,
                metadata={
                    "model": "MiniMax-H3",
                    "case": "T01_P1",
                    "seed": 0,
                    "variant": "LLHH050",
                    "rank": rank,
                    "run_id": root.name,
                    "tp_ranks": [rank],
                    "sp_ranks": dist.get_process_group_ranks(runner.model.seq_p_group) if args.sp > 1 else [rank],
                    "identity": {
                        "target": {"model": "MiniMax-H3", "global_size": item["size"], "frames": 243, "variant": "LLHH050"},
                        "input": {"prompt_sha256": hashlib.sha256(item["prompt"].encode()).hexdigest(), "seed": 0, "eval_manifest": str(WORK / "eval_set.json")},
                        "source": {"model_root": config["model_path"], "dit_checkpoint": config["dit_quantized_ckpt"]},
                    },
                    "record_shapes_debug_only": shape_mode,
                    "input_source": str(WORK / "eval_set.json"),
                    "config": json.loads(json.dumps({k: v for k, v in runner.config.items() if k != "device_mesh"}, default=str)),
                },
            )
            with capture:

                def segment(*a, **kw):
                    return capture.call(original_segment, *a, **kw)

                runner.run_segment = segment
                for repeat in range(2):
                    before = query_gpu_boundary() if rank == 0 else None
                    if rank == 0 and any(x["pid"] not in pids for gpu in before.get("devices", []) for x in gpu["processes"]):
                        raise RuntimeError("Other GPU process at profiling boundary")
                    obs.reset(audio=True)
                    pipe.generate(save_result_path=str(capture_root / f"capture_{repeat}.mp4"), **inputs)
                    torch.cuda.synchronize()
                    dist.barrier()
                    after = query_gpu_boundary() if rank == 0 else None
                    if rank == 0:
                        row = {"before": before, "after": after, "resource": boundary_verdict(before, after, set(pids)), "steps": obs.export(), "diagnostic_not_formal_latency": True}
                        (capture_root / f"request_{repeat}.json").write_text(json.dumps(row, indent=2) + "\n")
        runner.run_segment = original_segment
        runner.model.infer = original
        obs.detach()
    if rank == 0:
        (root / "done.json").write_text(json.dumps({"exit": "complete", "ranks": args.sp, "record_shapes": args.shapes}) + "\n")


if __name__ == "__main__":
    main()
