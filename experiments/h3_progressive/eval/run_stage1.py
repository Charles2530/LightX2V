"""Serial HHHH suite and grid-cost measurements using the existing runtime."""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "experiments/h3_progressive"
sys.path.insert(0, str(ROOT / "tools/h3_5090"))
from run_formal import configure_environment, install_research_patches

configure_environment()
from request_measurement import H3RequestObservation, boundary_verdict, query_gpu_boundary


def write(path, data):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(data, ensure_ascii=False, indent=2, default=str) + "\n")
    temp.replace(path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["suite", "floor"], required=True)
    p.add_argument("--output", required=True)
    p.add_argument("--ids", nargs="*")
    p.add_argument("--seeds", nargs="*", type=int, default=[0, 1, 2])
    args = p.parse_args()
    output = Path(args.output).resolve()
    output.mkdir(parents=True, exist_ok=True)
    import torch
    from PIL import Image
    from loguru import logger

    from lightx2v import LightX2VPipeline
    from lightx2v.models.networks.minimax_h3.packing import prepare_keyframe_image

    manifest = json.loads((WORK / "eval_set.json").read_text())
    config = json.loads((WORK / "P1/HHHH/config.json").read_text())
    for k in ["device_mesh", "tensor_parallel", "cfg_parallel", "pipefusion_parallel"]:
        config.pop(k, None)
    config["changing_resolution"] = False
    config["warmup"] = False
    profiles = {}

    def capture(message):
        m = re.search(r"Level[12]_Log (.*?) cost ([\d.]+) seconds", message.record["message"])
        if m:
            profiles.setdefault(m[1], []).append(float(m[2]))

    logger.add(capture, level="INFO")
    install_research_patches(config, output)
    write(output / "config.json", config)
    with LightX2VPipeline(config) as pipe:
        runner = pipe.runner
        observer = H3RequestObservation(runner)
        # Actual block source tensors, excluding resident pre/post/AdaLN tables.
        inventory = []
        for i, block in enumerate(runner.model.transformer_weights.blocks):
            tensors = block.state_dict()
            seen = set()
            nbytes = 0
            pinned = True
            for tensor in tensors.values():
                if not isinstance(tensor, torch.Tensor) or tensor.device.type != "cpu":
                    continue
                key = (tensor.data_ptr(), tensor.numel(), tensor.dtype)
                if key in seen:
                    continue
                seen.add(key)
                nbytes += tensor.numel() * tensor.element_size()
                pinned = pinned and tensor.is_pinned()
            inventory.append({"block": i, "bytes": nbytes, "all_cpu_sources_pinned": pinned})
        write(
            output / "weight_transfer.json",
            {
                "block_offload": runner.model.block_offload,
                "blocks": inventory,
                "bytes_one_cycle": sum(x["bytes"] for x in inventory),
                "note": "One prefetch per block including next-step block 0. Initial buffer fill adds one block when manager.need_init_first_buffer. Not physical PCIe traffic measured by a counter.",
            },
        )

        def request(item, seed, path, enabled=True, verify_against=None, size=None):
            inputs = {"task": item["task"], "seed": seed, "prompt": item["prompt"], "num_frames": item["num_frames"], "size": size or item["size"], "save_result_path": str(path / "video.mp4")}
            inputs.update({k: str(ROOT / v["path"]) for k, v in item["inputs"].items()})
            path.mkdir(parents=True, exist_ok=True)
            before = query_gpu_boundary()
            if any(p["pid"] != os.getpid() for gpu in before.get("devices", []) for p in gpu["processes"]):
                write(path / "resource_before.json", before)
                raise RuntimeError("Other GPU process at request boundary; not starting measured request")
            observer.reset(enabled=enabled, audio=True)
            profiles.clear()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            pipe.generate(**inputs)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
            after = query_gpu_boundary()
            rows = observer.export()
            finals = tuple(x.cpu() for x in observer.finals)
            audio = torch.stack(observer.audio_trajectory).cpu() if observer.audio_trajectory else None
            torch.save({"video": finals[0], "audio": finals[1], "audio_trajectory": audio}, path / "latents.pt")
            result = {
                "id": item["id"],
                "seed": seed,
                "task": item["task"],
                "frames": item["num_frames"],
                "size": inputs["size"],
                "wall_s": elapsed,
                "profiles": dict(profiles),
                "steps": rows,
                "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
                "resource_before": before,
                "resource_after": after,
                "resource": boundary_verdict(before, after, {os.getpid()}),
                "changing_resolution": False,
                "observation_enabled": enabled,
                "latent_capture_in_request": True,
            }
            if verify_against:
                ref = torch.load(verify_against, map_location="cpu", weights_only=True)
                result["latent_regression"] = {k: {"equal": torch.equal(x, ref[k]), "max_abs_diff": float((x - ref[k]).abs().max())} for k, x in zip(("video", "audio"), finals)}
                if not all(v["equal"] for v in result["latent_regression"].values()):
                    write(path / "metrics.json", result)
                    raise RuntimeError("HHHH numerical invariance failed")
            write(path / "metrics.json", result)
            print("REQUEST", item["id"], seed, inputs["size"], round(elapsed, 3), result["resource"], flush=True)
            observer.reset()
            return result

        items = [x for x in manifest["prompts"] if not args.ids or x["id"] in args.ids]
        if args.mode == "floor":
            item = next(x for x in manifest["prompts"] if x["id"] == "T01_P1")
            for rate in [1.0, 0.75, 0.5, 0.375, 0.25]:
                size = [round(48 * rate / 2) * 32, round(84 * rate / 2) * 32]
                group = output / f"rate_{rate:g}"
                request(item, 0, group / "warmup", size=size)
                for repeat in range(3):
                    request(item, 0, group / f"repeat_{repeat}", size=size)
        else:
            for item in items:
                group = output / item["id"]
                if all((group / f"seed_{seed}/metrics.json").exists() for seed in args.seeds):
                    continue
                request(item, 0, group / "warmup")
                if item == items[0] and not (output / "invariance_instrumented/metrics.json").exists():
                    request(item, 0, output / "invariance_original", enabled=False)
                    request(item, 0, output / "invariance_instrumented", verify_against=output / "invariance_original/latents.pt")
                for seed in args.seeds:
                    path = group / f"seed_{seed}"
                    if (path / "metrics.json").exists():
                        continue
                    result = request(item, seed, path)
                    if item["inputs"]:
                        for side, key in [("first", "image_path"), ("last", "last_frame_path")]:
                            if key in item["inputs"]:
                                image = Image.open(ROOT / item["inputs"][key]["path"]).convert("RGB")
                                prepare_keyframe_image(image, item["size"][0], item["size"][1], side == "first").save(path / f"input_{side}.png")
        observer.detach()
    write(output / "done.json", {"exit": "complete", "mode": args.mode})


if __name__ == "__main__":
    main()
