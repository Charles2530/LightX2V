"""Capture one selected real H3 step per profiler session to bound trace volume."""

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
    parser = argparse.ArgumentParser()
    parser.add_argument("--sp", type=int, choices=[1, 2], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--shapes", action="store_true")
    parser.add_argument("--both", action="store_true")
    args = parser.parse_args()
    import torch
    import torch.distributed as dist

    from lightx2v import LightX2VPipeline
    from tools.profile.capture import Capture

    root = args.output.resolve()
    root.mkdir(parents=True, exist_ok=True)
    config = json.loads((WORK / "P1/HHHH/config.json").read_text())
    for key in ["device_mesh", "tensor_parallel", "cfg_parallel", "pipefusion_parallel"]:
        config.pop(key, None)
    config.update(changing_resolution=True, resolution_rate=[0.5], changing_resolution_steps=[2], warmup=False, seq_parallel=args.sp > 1)
    config["parallel"]["seq_p_size"] = args.sp
    item = json.loads((WORK / "eval_set.json").read_text())["prompts"][0]
    rank = int(os.environ.get("RANK", 0))
    install_research_patches(config, root)
    with LightX2VPipeline(config) as pipe:
        obs = H3RequestObservation(pipe.runner)
        pids = [None] * args.sp
        dist.all_gather_object(pids, os.getpid())
        inputs = {"task": "t2av", "prompt": item["prompt"], "seed": 0, "size": item["size"], "num_frames": 243}
        pipe.generate(save_result_path=str(root / "model_warmup.mp4"), **inputs)
        torch.cuda.synchronize()
        dist.barrier()
        # This local PyTorch/CUPTI build emits no GPU events in its first
        # profiler session (reproduced in stage2/kineto_probe). Initialize it
        # with a labeled tiny GPU call before capturing any model scope.
        with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]):
            probe = torch.ones(1024, device="cuda") * 2
            torch.cuda.synchronize()
        del probe
        original = pipe.runner.model.infer
        for shape_mode in [False, True] if args.both else [args.shapes]:
            mode_root = root / ("shapes" if shape_mode else "clean") if args.both else root
            mode_root.mkdir(exist_ok=True)
            for step, stage in [(0, "low"), (2, "high")]:
                capture_root = mode_root / f"step_{step}_{stage}"
                capture_root.mkdir(exist_ok=True)
                metadata = {
                    "rank": rank,
                    "run_id": root.name,
                    "tp_ranks": [rank],
                    "sp_ranks": dist.get_process_group_ranks(pipe.runner.model.seq_p_group) if args.sp > 1 else [rank],
                    "identity": {
                        "target": {"model": "MiniMax-H3", "variant": "LLHH050", "step": step, "global_size": item["size"], "frames": 243},
                        "input": {"prompt_sha256": hashlib.sha256(item["prompt"].encode()).hexdigest(), "seed": 0},
                        "source": {"checkpoint": config["dit_quantized_ckpt"], "source_root": str(ROOT)},
                    },
                    "shape_debug": shape_mode,
                }
                with Capture(capture_root / f"rank_{rank}", enabled=True, warmup=0, count=1, record_shapes=shape_mode, metadata=metadata) as capture:

                    def target(inputs):
                        with torch.profiler.record_function(f"h3.step_{step}.{stage}"):
                            return original(inputs)

                    def infer(inputs):
                        if pipe.runner.scheduler.step_index == step:
                            return capture.call(target, inputs)
                        return original(inputs)

                    pipe.runner.model.infer = infer
                    for repeat in range(1):
                        before = query_gpu_boundary() if rank == 0 else None
                        if rank == 0 and any(p["pid"] not in pids for gpu in before.get("devices", []) for p in gpu["processes"]):
                            raise RuntimeError("Foreign GPU process at request boundary")
                        obs.reset(audio=True)
                        pipe.generate(save_result_path=str(capture_root / f"capture_{repeat}.mp4"), **inputs)
                        torch.cuda.synchronize()
                        dist.barrier()
                        after = query_gpu_boundary() if rank == 0 else None
                        if rank == 0:
                            (capture_root / f"request_{repeat}.json").write_text(
                                json.dumps(
                                    {"before": before, "after": after, "resource": boundary_verdict(before, after, set(pids)), "steps": obs.export(), "diagnostic_not_formal_latency": True}, indent=2
                                )
                                + "\n"
                            )
                pipe.runner.model.infer = original
        obs.detach()
    if rank == 0:
        (root / "done.json").write_text(json.dumps({"exit": "complete", "sp": args.sp, "shapes": args.shapes}) + "\n")


if __name__ == "__main__":
    main()
