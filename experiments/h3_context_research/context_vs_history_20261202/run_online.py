"""Same-device warmups and interleaved paired requests, all deployed overhead included."""

import argparse
import json
import os
import re
import sys
import time
import types
from pathlib import Path

WORK = Path(__file__).resolve().parent
ROOT = Path("/mnt/afs_1/charles/codes/5090/LightX2V-main")
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
for key, leaf in [("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TRITON_CACHE_DIR", "triton"), ("CUDA_CACHE_PATH", "cuda")]:
    os.environ.setdefault(key, str(WORK / "cache" / leaf))
sys.path[:0] = [str(ROOT), str(ROOT / "tools/h3_5090")]
from run_formal import configure_environment

configure_environment()
import torch
from common import SCENES, write
from loguru import logger
from online_scheduler import HistoryScheduler, device_model

from lightx2v import LightX2VPipeline
from lightx2v.models.schedulers.minimax_h3.scheduler import MiniMaxH3Scheduler


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ids", nargs="+", default=SCENES)
    p.add_argument("--phase", choices=["primary", "matched"], default="primary")
    p.add_argument("--repeats", type=int, default=3)
    a = p.parse_args()
    torch.set_grad_enabled(False)
    torch.set_num_threads(8)
    config = json.loads((WORK / "config.json").read_text())
    config.update(token_saturation=False, token_saturation_tau_red=None, token_saturation_oracle_dir=None)
    profiles = {}

    def capture(message):
        m = re.search(r"Level[12]_Log (.*?) cost ([\d.]+) seconds", message.record["message"])
        if m:
            profiles.setdefault(m[1], []).append(float(m[2]))

    logger.add(capture, level="INFO")
    with LightX2VPipeline(config) as pipe:
        runner = pipe.runner
        original = runner.model.infer
        forward_times = []

        def infer(self, inputs):
            torch.cuda.synchronize()
            s = time.perf_counter()
            r = original(inputs)
            torch.cuda.synchronize()
            forward_times.append(time.perf_counter() - s)
            return r

        runner.model.infer = types.MethodType(infer, runner.model)
        for scene in a.ids:
            item = json.loads((WORK / "data" / scene / "request.json").read_text())
            request = {k: v for k, v in item.items() if k not in ["return_result_tensor", "seed"]}
            projections = device_model(torch.load(WORK / "projections.pt", map_location="cpu", weights_only=True), "cuda")
            models = {
                method: {k: device_model(torch.load(WORK / "checkpoints" / scene / f"{method}_k{k}.pt", weights_only=False, map_location="cpu"), "cuda") for k in [2, 3]} for method in ["B", "C"]
            }
            methods = ["dense", "freeze", "B", "C"] if a.phase == "primary" else ["A_matched", "B_matched", "C_matched"]
            masks = None
            if a.phase == "matched":
                masks = torch.load(WORK / "fixed_masks" / f"{scene}.pt", weights_only=True)
            planned = [("warmup", method, 0) for method in methods]
            for rep in range(a.repeats):
                order = methods[rep % len(methods) :] + methods[: rep % len(methods)]
                planned += [("measured", m, rep) for m in order]
            for phase, method, rep in planned:
                dest = WORK / "online" / scene / f"{method}_{phase}{rep}"
                if (dest / "timing.json").exists():
                    continue
                dest.mkdir(parents=True, exist_ok=True)
                with pipe.config.temporarily_unlocked():
                    pipe.config.update({"token_saturation": method != "dense"})
                if method == "dense":
                    scheduler = MiniMaxH3Scheduler(pipe.config)
                else:
                    scheduler = HistoryScheduler(pipe.config, method, models.get(method[0], {}), projections, masks)
                runner.scheduler = scheduler
                runner.model.set_scheduler(scheduler)
                saved = {}
                decoder = runner.run_vae_decoder

                def decode(self, video, audio, decoder=decoder, saved=saved):
                    saved["video"] = video.detach().clone()
                    saved["audio"] = audio.detach().clone()
                    return decoder(video, audio)

                runner.run_vae_decoder = types.MethodType(decode, runner)
                profiles.clear()
                forward_times.clear()
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                s = time.perf_counter()
                pipe.generate(**request, seed=0, save_result_path=str(dest / "video.mp4"))
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - s
                runner.run_vae_decoder = decoder
                row = {
                    "scene": scene,
                    "method": method,
                    "phase": phase,
                    "repeat": rep,
                    "request_s": elapsed,
                    "dit_s": sum(forward_times),
                    "forwards": forward_times.copy(),
                    "peak_gib": torch.cuda.max_memory_allocated() / 2**30,
                    "profiles": profiles.copy(),
                    "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
                    "seed": 0,
                    "classification": "real inference",
                    "request_scope": "pipe.generate including text/image encoding, DiT, policy, VAE, audio and H264/AAC save; excludes model load and diagnostic CPU IO",
                    "paired_order": methods[rep % len(methods) :] + methods[: rep % len(methods)],
                    "policy_s": scheduler.policy_seconds if method != "dense" else 0.0,
                    "pack_s": scheduler.pack_seconds if method != "dense" else 0.0,
                    "curve": scheduler.measurements if method != "dense" else [],
                }
                if phase == "measured" and rep == 0:
                    torch.save({k: v.cpu() for k, v in saved.items()}, dest / "final_latents.pt")
                    if method != "dense":
                        torch.save([{k: v.cpu() if torch.is_tensor(v) else v for k, v in r.items()} for r in scheduler.records], dest / "records.pt")
                        torch.save(scheduler.freeze_at.cpu(), dest / "freeze_at.pt")
                    jobs = WORK / "jobs" / scene / ("dense" if method == "dense" else method)
                    jobs.mkdir(parents=True, exist_ok=True)
                    # Reference full-length video, not cropped or repeated screenshots.
                    os.link(dest / "video.mp4", jobs / "video.mp4") if not (jobs / "video.mp4").exists() else None
                    write(jobs / "job.json", {"scene": scene, "method": method, "phase": "online", "classification": "real inference", "k": None})
                    write(jobs / "decode.json", {"frames": item["num_frames"], "classification": "real inference"})
                write(dest / "timing.json", row)
                print("TIMING_DONE", scene, method, phase, rep, json.dumps({k: row[k] for k in ["request_s", "dit_s", "policy_s", "pack_s", "peak_gib", "curve"]}), flush=True)
                del saved


if __name__ == "__main__":
    main()
