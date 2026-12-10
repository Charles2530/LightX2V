"""Single-GPU matched-policy inference with explicit probe and main-path timing."""

import argparse
import json
import os
import re
import sys
import time
import types
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WORK = Path(__file__).resolve().parent
sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
for key, leaf in [("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TRITON_CACHE_DIR", "triton"), ("CUDA_CACHE_PATH", "cuda")]:
    os.environ.setdefault(key, str(WORK / "cache" / leaf))
sys.path[:0] = [str(ROOT), str(ROOT / "tools/h3_5090")]
from run_formal import configure_environment

configure_environment()
import torch
from criteria_scheduler import CriteriaScheduler
from loguru import logger

from lightx2v import LightX2VPipeline
from lightx2v.models.schedulers.minimax_h3.scheduler import MiniMaxH3Scheduler


def write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", nargs="+", required=True)
    parser.add_argument("--strategies", nargs="+", default=["A", "B", "C", "D"])
    parser.add_argument("--budgets", nargs="+", type=float, default=[0.3, 0.5])
    parser.add_argument("--dense-seeds", nargs="+", type=int, default=[0, 1, 2])
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    config = json.loads((WORK / "config.json").read_text())
    config.update(token_saturation=False, token_saturation_oracle_dir=None, token_saturation_tau_red=None)
    items = {item["id"]: item for item in json.loads((ROOT / "experiments/h3_progressive/eval_set.json").read_text())["prompts"]}
    profiles = {}

    def capture(message):
        match = re.search(r"Level[12]_Log (.*?) cost ([\d.]+) seconds", message.record["message"])
        if match:
            profiles.setdefault(match[1], []).append(float(match[2]))

    logger.add(capture, level="INFO")
    with LightX2VPipeline(config) as pipe:
        runner = pipe.runner
        native_infer = runner.model.infer
        timings = []

        def infer(self, inputs):
            torch.cuda.synchronize()
            started = time.perf_counter()
            result = native_infer(inputs)
            torch.cuda.synchronize()
            timings.append(time.perf_counter() - started)
            return result

        runner.model.infer = types.MethodType(infer, runner.model)
        for scene in args.ids:
            item = items[scene]
            request = {"task": item["task"], "prompt": item["prompt"], "size": item["size"], "num_frames": item["num_frames"]}
            request.update({key: str(ROOT / value["path"]) for key, value in item["inputs"].items()})
            folder = WORK / "online" / scene
            folder.mkdir(parents=True, exist_ok=True)
            planned = [("dense", 0, seed) for seed in args.dense_seeds]
            planned += [(strategy, budget, 0) for budget in args.budgets for strategy in args.strategies]
            warmed = set()
            for strategy, budget, seed in planned:
                name = f"dense_seed{seed}" if strategy == "dense" else f"{strategy}_{int(budget * 100)}_seed{seed}"
                dest = folder / name
                if (dest / "timing.json").exists():
                    continue
                dest.mkdir(exist_ok=True)
                with pipe.config.temporarily_unlocked():
                    pipe.config.update({"token_saturation": strategy != "dense", "token_saturation_max_ratio": budget if budget else 0.6})
                scheduler = MiniMaxH3Scheduler(pipe.config) if strategy == "dense" else CriteriaScheduler(pipe.config, strategy, budget, lambda: runner.model.infer(runner.inputs))
                runner.scheduler = scheduler
                runner.model.set_scheduler(scheduler)
                # Warm both packed-row budgets and next-sigma probes before timing.
                warm_key = (budget, strategy != "A" and strategy != "dense")
                if warm_key not in warmed:
                    print("WARMUP", scene, name, flush=True)
                    warm = folder / f"warmup_{name}.mp4"
                    pipe.generate(**request, seed=seed, save_result_path=str(warm))
                    warmed.add(warm_key)
                profiles.clear()
                timings.clear()
                snapshots = []
                decode = runner.run_vae_decoder

                def decoder(self, video_rows, audio_rows, dest=dest, decode=decode):
                    torch.save({"video": video_rows.cpu(), "audio": audio_rows.cpu()}, dest / "final_latents.pt")
                    return decode(video_rows, audio_rows)

                runner.run_vae_decoder = types.MethodType(decoder, runner)
                if strategy == "dense":
                    post = scheduler.step_post

                    def dense_post(self, snapshots=snapshots, post=post):
                        cv = self.num_condition_video_rows
                        snapshots.append(
                            {"forward": self.step_index + 1, "video_x0": (self.video_latents[cv:].float() + self.video_sigmas[self.step_index] * self.video_noise_pred[cv:].float()).cpu()}
                        )
                        post()

                    scheduler.step_post = types.MethodType(dense_post, scheduler)
                torch.cuda.synchronize()
                torch.cuda.reset_peak_memory_stats()
                started = time.perf_counter()
                pipe.generate(**request, seed=seed, save_result_path=str(dest / "video.mp4"))
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - started
                runner.run_vae_decoder = decode
                probe = scheduler.probe_seconds if strategy != "dense" else 0.0
                total = sum(timings)
                row = {
                    "scene": scene,
                    "strategy": strategy,
                    "target_budget": budget,
                    "seed": seed,
                    "request_seconds": elapsed,
                    "dit_all_forwards_seconds": total,
                    "dit_main_forwards_seconds": total,
                    "probe_seconds": probe,
                    "model_forward_count": len(timings),
                    "individual_forward_seconds": timings,
                    "dit_including_policy_seconds": sum(profiles.get("Run Dit every step", [])),
                    "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                    "profiles": profiles.copy(),
                    "visible_gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
                    "size": item["size"],
                    "frames": item["num_frames"],
                    "fps": 24,
                }
                if strategy != "dense":
                    # Main calls are 0,1,6,11 for probed policies; A has four calls.
                    main_indices = [0, 1, 6, 11] if strategy != "A" else [0, 1, 2, 3]
                    row["dit_main_forwards_seconds"] = sum(timings[i] for i in main_indices)
                    row.update(curve=scheduler.measurements, probe_forward_count=scheduler.probe_forwards, calibrated_p=scheduler.per_active_fraction, freeze_counts=scheduler.freeze_counts)
                    torch.save(scheduler.records_to_save, dest / "scores_and_commits.pt")
                    expected = scheduler.freeze_counts[2] / row["curve"][0]["active_rows"]
                    assert abs(row["curve"][3]["frozen_before"] - expected) < 1e-6
                    assert len(timings) == (4 if strategy == "A" else 12)
                else:
                    torch.save(snapshots, dest / "drafts.pt")
                write(dest / "timing.json", row)
                print(
                    "ONLINE_DONE",
                    scene,
                    name,
                    json.dumps({key: row[key] for key in ["request_seconds", "dit_all_forwards_seconds", "dit_main_forwards_seconds", "probe_seconds", "model_forward_count"]}),
                    flush=True,
                )
            print("SCENE_COMPLETE", scene, flush=True)


if __name__ == "__main__":
    main()
