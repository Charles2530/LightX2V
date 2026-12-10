"""Frozen-test parameters, genuine closed-loop6methods, warmed interleaved request timing."""

import argparse
import json
import os
import re
import time
import types

from common import SEEDS, SPLITS, WORK, request, write
from guide import TIMINGS, install
from scheduler import ContextScheduler

from runtime import LightX2VPipeline, MiniMaxH3Scheduler, device_model, torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ids", nargs="+")
    p.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--point", type=int, default=1)
    p.add_argument("--methods", nargs="+")
    a = p.parse_args()
    torch.set_num_threads(8)
    torch.set_grad_enabled(False)
    install()
    params = json.loads((WORK / "frozen_parameters.json").read_text())
    params["point"] = a.point
    models = {k: device_model(torch.load(WORK / f"models_k{k}.pt", weights_only=False)) for k in [1, 2, 3]}
    verifiers = device_model(torch.load(WORK / "verifiers.pt", weights_only=False))
    config = json.loads((WORK / "config.json").read_text())
    profiles = {}
    from loguru import logger

    def capture(msg):
        match = re.search(r"Level[12]_Log (.*?) cost ([\d.]+) seconds", msg.record["message"])
        if match:
            profiles.setdefault(match[1], []).append(float(match[2]))

    logger.add(capture, level="INFO")
    with LightX2VPipeline(config) as pipe:
        runner = pipe.runner
        # Both real schedules use their own prebuilt modulation tables; load before all request timing.
        from lightx2v.models.networks.minimax_h3.adaln_cache import load_persistent_adaln_cache

        three_config = dict(pipe.config)
        three_config["infer_steps"] = 3
        cache3, norm3 = load_persistent_adaln_cache(three_config, "cuda")
        runner.model.transformer_infer._adaln_cache.update(cache3)
        runner.model.transformer_infer._norm_out_cache.update(norm3)
        native = runner.model.infer
        forwards = []

        def infer(self, inputs):
            torch.cuda.synchronize()
            start = time.perf_counter()
            r = native(inputs)
            torch.cuda.synchronize()
            forwards.append(time.perf_counter() - start)
            return r

        runner.model.infer = types.MethodType(infer, runner.model)
        for scene in a.ids or SPLITS["test"]:
            for seed in a.seeds:
                trajectory = torch.load(WORK / "trajectories" / scene / f"seed_{seed}/trajectory.pt", weights_only=True, map_location="cpu")
                prefix = trajectory["condition"].to("cuda")
                methods = a.methods or ["dense", "HHH", "freeze", "first", "verify", "guide", "joint"]
                plan = [("warmup", m, -1) for m in methods]
                for rep in range(a.repeats):
                    plan += [("measured", m, rep) for m in methods[rep % len(methods) :] + methods[: rep % len(methods)]]
                for phase, method, rep in plan:
                    out = WORK / "closed" / f"point{a.point}" / scene / f"seed_{seed}" / f"{method}_{phase}{rep}"
                    out.mkdir(parents=True, exist_ok=True)
                    if phase == "measured" and (out / "timing.json").exists():
                        continue
                    with pipe.config.temporarily_unlocked():
                        pipe.config.update({"infer_steps": 3 if method == "HHH" else 4, "token_saturation": method not in ["dense", "HHH"], "token_saturation_tau_red": None})
                    scheduler = MiniMaxH3Scheduler(pipe.config) if method in ["dense", "HHH"] else ContextScheduler(pipe.config, method, params, models, verifiers)
                    prepare = scheduler.prepare

                    def aligned(self, *args, prepare=prepare, prefix=prefix, **kwargs):
                        prepare(*args, **kwargs)
                        self.video_latents[: len(prefix)] = prefix
                        if hasattr(self, "condition_rows"):
                            self.condition_rows = prefix.clone()

                    scheduler.prepare = types.MethodType(aligned, scheduler)
                    runner.scheduler = scheduler
                    runner.model.set_scheduler(scheduler)
                    saved = {}
                    decode = runner.run_vae_decoder

                    def decoder(self, video, audio, decode=decode, saved=saved):
                        saved["video"] = video.detach().clone()
                        saved["audio"] = audio.detach().clone()
                        return decode(video, audio)

                    runner.run_vae_decoder = types.MethodType(decoder, runner)
                    profiles.clear()
                    forwards.clear()
                    TIMINGS.clear()
                    torch.cuda.synchronize()
                    torch.cuda.reset_peak_memory_stats()
                    start = time.perf_counter()
                    pipe.generate(**request(scene, seed), save_result_path=str(out / "video.mp4"))
                    torch.cuda.synchronize()
                    elapsed = time.perf_counter() - start
                    runner.run_vae_decoder = decode
                    row = {
                        "scene": scene,
                        "seed": seed,
                        "method": method,
                        "phase": phase,
                        "repeat": rep,
                        "point": a.point,
                        "request_s": elapsed,
                        "dit_per_step_s": forwards.copy(),
                        "dit_s": sum(forwards),
                        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
                        "policy_s": getattr(scheduler, "policy_s", 0.0),
                        "pack_s": getattr(scheduler, "pack_s", 0.0),
                        "match_correct_s": getattr(scheduler, "match_correct_s", 0.0),
                        "verification_s": getattr(scheduler, "verification_s", 0.0),
                        "actual_video_sigmas": scheduler.video_sigmas.tolist(),
                        "guide_attention_pv": "native FP8PV plus same-mask BF16PV correction; beta0 native bypass",
                        "guidance_implementation": "two layer experimental correction; extra attention work included in DiT",
                        "guide_attention_correction_ms": sum(start.elapsed_time(end) for start, end in TIMINGS),
                        "guide_layers_executed": len(TIMINGS),
                        "guide_setup_s": getattr(scheduler, "guide_setup_s", 0.0),
                        "curve": getattr(scheduler, "curve", []),
                        "profiles": profiles.copy(),
                        "conditioning": "saved observable pre-generation prefix; regular encoding+prefixcopy timed",
                        "gpu": os.environ.get("CUDA_VISIBLE_DEVICES"),
                        "classification": "real inference",
                        "scope": "pipe.generate including normal encoders,DiT,all policies,VAE,audio,full-lengthsave; excludes load/warmup/diagnosticCPUwrite",
                    }
                    if method == "dense":
                        cv = trajectory["geometry"]["num_condition_video_rows"]
                        row["dense_video_max_abs_vs_saved"] = float((saved["video"][cv:].cpu() - trajectory["drafts"][3]).abs().max())
                        row["dense_audio_max_abs_vs_saved"] = float((saved["audio"].cpu() - trajectory["draft_audio"][3]).abs().max())
                        assert row["dense_video_max_abs_vs_saved"] == 0, row
                        assert row["dense_audio_max_abs_vs_saved"] == 0, row
                    if phase == "measured" and rep == 0:
                        torch.save({k: v.cpu() for k, v in saved.items()}, out / "final_latents.pt")
                        if method not in ["dense", "HHH"]:
                            torch.save([{k: v.cpu() if torch.is_tensor(v) else v for k, v in r.items()} for r in scheduler.records], out / "records.pt")
                            torch.save(scheduler.freeze_at.cpu(), out / "freeze_at.pt")
                    write(out / "timing.json", row)
                    print("CLOSED_DONE", scene, seed, method, phase, rep, elapsed, sum(forwards), flush=True)


if __name__ == "__main__":
    main()
