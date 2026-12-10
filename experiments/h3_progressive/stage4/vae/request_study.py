"""Full HH/HHHH request A/B; default latents invariant, decode drift explicit."""

import argparse
import json
import os
import re
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
WORK = ROOT / "experiments/h3_progressive"
S = WORK / "stage4/vae"
sys.path.insert(0, str(ROOT / "tools/h3_5090"))
from run_formal import configure_environment, install_research_patches

configure_environment()
from request_measurement import H3RequestObservation, boundary_verdict, query_gpu_boundary


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--sp", type=int, choices=[1, 2], required=True)
    parser.add_argument("--candidate", choices=["fp8blocks", "stream"], default="fp8blocks")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--launch-record", type=Path)
    parser.add_argument("--workload-record", type=Path)
    args = parser.parse_args()
    if args.candidate == "stream" and args.sp != 1:
        parser.error("stream follow-up currently supports only SP1")
    if bool(args.launch_record) != bool(args.workload_record) or (args.workload_record and args.sp != 1):
        parser.error("workload scope requires both record paths and SP1")
    import copy

    import torch
    import torch.distributed as dist

    from lightx2v import LightX2VPipeline
    from lightx2v.models.networks.minimax_h3.adaln_cache import load_persistent_adaln_cache
    from lightx2v.models.schedulers.minimax_h3.scheduler import MiniMaxH3Scheduler
    from lightx2v.models.video_encoders.hf.minimax_h3.decode_optimizations import quantize_decoder_blocks

    out = args.output or S / f"{'stream_' if args.candidate == 'stream' else ''}requests_sp{args.sp}"
    out.mkdir(exist_ok=args.candidate != "stream")
    config = json.loads((WORK / "stage1/baseline/config.json").read_text())
    for k in ["device_mesh", "tensor_parallel", "cfg_parallel", "pipefusion_parallel"]:
        config.pop(k, None)
    config["parallel"]["seq_p_size"] = args.sp
    config["seq_parallel"] = args.sp > 1
    config["warmup"] = False
    rank = int(os.environ.get("RANK", 0))
    install_research_patches(config, out)
    manifest = json.loads((WORK / "eval_set.json").read_text())
    item = manifest["prompts"][0]
    profiles = {}
    from loguru import logger

    def log(message):
        m = re.search(r"Level[12]_Log (.*?) cost ([\d.]+) seconds", message.record["message"])
        if m:
            profiles.setdefault(m[1], []).append(float(m[2]))

    logger.add(log, level="INFO")
    refs = {}
    results = []
    with LightX2VPipeline(config) as pipe:
        obs = H3RequestObservation(pipe.runner)
        decoder = copy.deepcopy(pipe.runner.video_vae.decoder)
        original_decode = pipe.runner.video_vae.decode
        original_save = pipe.runner.process_images_after_vae_decoder

        def stream_save():
            from stream_study import write_video

            from lightx2v.models.video_encoders.hf.ltx2.audio_vae.ops import Audio

            runner = pipe.runner
            audio = Audio(waveform=runner.gen_audio[0].float().cpu(), sampling_rate=runner.audio_vae.sampling_rate)
            write_video(runner.video_vae, runner.gen_video, audio, runner.input_info.save_result_path, True)
            return {"video": None, "audio": None}

        pids = [None] * args.sp
        dist.all_gather_object(pids, os.getpid())
        for steps, quant in [(4, False), (2, False), (4, True), (2, True)]:
            label = ("HHHH" if steps == 4 else "HH") + (f"_{args.candidate}" if quant else "_baseline")
            folder = out / label
            folder.mkdir(exist_ok=True)
            pipe.runner.video_vae.decoder = copy.deepcopy(decoder)
            if quant and args.candidate == "fp8blocks":
                quantize_decoder_blocks(pipe.runner.video_vae)
            pipe.runner.video_vae.decode = original_decode
            pipe.runner.process_images_after_vae_decoder = original_save
            if quant and args.candidate == "stream":
                # Defer video decoding to the save phase; audio remains decoded
                # by the original run_vae_decoder. Total request scope is intact.
                pipe.runner.video_vae.decode = lambda latent: latent
                pipe.runner.process_images_after_vae_decoder = stream_save
            with pipe.config.temporarily_unlocked():
                pipe.config["infer_steps"] = steps
            pipe.runner.scheduler = MiniMaxH3Scheduler(pipe.config)
            pipe.runner.model.set_scheduler(pipe.runner.scheduler)
            pipe.runner.model.transformer_infer._adaln_cache, pipe.runner.model.transformer_infer._norm_out_cache = load_persistent_adaln_cache(pipe.config, "cuda")
            inputs = {"task": "t2av", "prompt": item["prompt"], "seed": 0, "size": item["size"], "num_frames": 243}
            obs.reset()
            pipe.generate(save_result_path=str(folder / "warmup.mp4"), **inputs)
            torch.cuda.synchronize()
            dist.barrier()
            values = []
            for repeat in range(3):
                before = query_gpu_boundary() if rank == 0 else None
                obs.reset()
                profiles.clear()
                dist.barrier()
                start = time.perf_counter()
                pipe.generate(save_result_path=str(folder / f"measured_{repeat}.mp4"), **inputs)
                torch.cuda.synchronize()
                wall = time.perf_counter() - start
                after = query_gpu_boundary() if rank == 0 else None
                local = {"wall_s": wall, "profiles": dict(profiles), "steps": obs.export(), "peak_gib": torch.cuda.max_memory_allocated() / 2**30}
                ranks = [None] * args.sp
                dist.all_gather_object(ranks, local)
                if rank == 0:
                    values.append({"wall_s": max(r["wall_s"] for r in ranks), "ranks": ranks, "resource": boundary_verdict(before, after, set(pids))})
                    if repeat == 0:
                        finals = tuple(x.cpu() for x in obs.finals)
                        refs[label] = finals
                        if not quant and args.sp == 1 and steps == 4:
                            frozen = torch.load(WORK / "stage1/baseline/T01_P1/seed_0/latents.pt", weights_only=True, map_location="cpu")
                            assert all(torch.equal(finals[i], frozen[k]) for i, k in enumerate(["video", "audio"]))
            if rank == 0:
                result = {"variant": label, "n": 1, "n_requests": 3, "hardware": f"{args.sp}xRTX5090", "median_wall_s": sorted(v["wall_s"] for v in values)[1], "requests": values}
                if quant:
                    before = refs[label.replace(f"_{args.candidate}", "_baseline")]
                    result["dit_latent_regression"] = {
                        k: {"equal": torch.equal(refs[label][i], before[i]), "max_abs_diff": float((refs[label][i] - before[i]).abs().max())} for i, k in enumerate(["video", "audio"])
                    }
                    assert all(r["equal"] for r in result["dit_latent_regression"].values())
                if args.candidate == "stream":
                    result["timing_note"] = "Streaming defers video decode into save; compare whole-request wall only, not the old VAE profiler region."
                (folder / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
                results.append(result)
                print("VAE_REQUEST", label, result["median_wall_s"], flush=True)
        obs.detach()
    if rank == 0:
        (out / "report.json").write_text(json.dumps(results, indent=2) + "\n")
        if args.workload_record:
            torch.cuda.synchronize()
            record = json.loads(args.launch_record.read_text())
            record.update(end=time.monotonic(), scope="launch through pipeline close, saved media and final CUDA synchronization; interpreter teardown checked separately")
            args.workload_record.write_text(json.dumps(record, indent=2) + "\n")
            # Obtain post-workload telemetry while the CUDA context still exists.
            # This grace period is outside every request timer.
            time.sleep(4)


if __name__ == "__main__":
    main()
