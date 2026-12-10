"""Isolate FP8 and FP8+stream in complete SP1/SP2 H3 requests."""

import argparse
import copy
import json
import os
import re
import sys
import time
import traceback
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
WORK = ROOT / "experiments/h3_progressive"
OUT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sp", type=int, choices=[1, 2], required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--ids", nargs="+", default=["T01_P1", "I01_P5", "F01_CLAP"])
    parser.add_argument("--launch-record", type=Path)
    parser.add_argument("--workload-record", type=Path)
    parser.add_argument("--debug-stages", action="store_true")
    parser.add_argument("--case-local", action="store_true", help="Compare all decoder modes before switching request geometry or denoising steps")
    args = parser.parse_args()
    sys.path.insert(0, str(ROOT / "tools/h3_5090"))
    from run_formal import configure_environment, install_research_patches

    configure_environment()
    import torch
    import torch.distributed as dist
    from loguru import logger
    from request_measurement import H3RequestObservation, boundary_verdict, query_gpu_boundary
    from streaming import verify_stream, write_stream

    from lightx2v import LightX2VPipeline
    from lightx2v.models.networks.minimax_h3.adaln_cache import load_persistent_adaln_cache
    from lightx2v.models.schedulers.minimax_h3.scheduler import MiniMaxH3Scheduler
    from lightx2v.models.video_encoders.hf.ltx2.audio_vae.ops import Audio
    from lightx2v.models.video_encoders.hf.minimax_h3.decode_optimizations import quantize_decoder_blocks

    rank = int(os.environ.get("RANK", 0))

    class DiagnosticPipeline(LightX2VPipeline):
        def __exit__(self, exc_type, exc_value, tb):
            if exc_type is not None:
                error = "".join(traceback.format_exception(exc_type, exc_value, tb))
                (args.output / f"exception_rank{rank}.txt").write_text(error)
                print(error, file=sys.stderr, flush=True)
            return super().__exit__(exc_type, exc_value, tb)

    if args.debug_stages:
        import faulthandler
        import signal

        faulthandler.register(signal.SIGUSR1, all_threads=True)

    def stage(name):
        if args.debug_stages:
            print("RANK_STAGE", rank, time.monotonic(), name, flush=True)

    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
    config = json.loads((WORK / "stage1/baseline/config.json").read_text())
    for key in ["device_mesh", "tensor_parallel", "cfg_parallel", "pipefusion_parallel"]:
        config.pop(key, None)
    config["parallel"]["seq_p_size"] = args.sp
    config["seq_parallel"] = args.sp > 1
    config["warmup"] = False
    install_research_patches(config, args.output)
    manifest = json.loads((WORK / "eval_set.json").read_text())
    items = [item for item in manifest["prompts"] if item["id"] in args.ids]
    profiles = {}

    def capture(message):
        match = re.search(r"Level[12]_Log (.*?) cost ([\d.]+) seconds", message.record["message"])
        if match:
            profiles.setdefault(match[1], []).append(float(match[2]))

    logger.add(capture, level="INFO")
    refs = {}
    results = []
    with DiagnosticPipeline(config) as pipe:
        observer = H3RequestObservation(pipe.runner)
        decoder = pipe.runner.video_vae.decoder
        fp8_decoder = copy.deepcopy(decoder)
        pipe.runner.video_vae.decoder = fp8_decoder
        quantize_decoder_blocks(pipe.runner.video_vae)
        original_decode = pipe.runner.video_vae.decode
        original_save = pipe.runner.process_images_after_vae_decoder
        validations = {}
        active = {}
        stream_times = {}
        pids = [None] * args.sp
        dist.all_gather_object(pids, os.getpid())

        def defer_decode(latent):
            if active.get("verify"):
                validation = verify_stream(pipe.runner.video_vae, latent, original_decode)
                validations[active["key"]] = validation
                if not validation["equal_float"] or validation["max_uint8_abs_diff"]:
                    torch.save(latent.cpu(), args.output / f"stream_conflict_rank{rank}.pt")
                    if rank == 0:
                        (args.output / "stream_numerical_conflict.json").write_text(json.dumps({"key": active["key"], **validation}, indent=2) + "\n")
                    raise RuntimeError("SP streaming differs from same-precision native decode; no performance claim")
            return latent

        def stream_save():
            runner = pipe.runner
            audio = Audio(waveform=runner.gen_audio[0].float().cpu(), sampling_rate=runner.audio_vae.sampling_rate) if rank == 0 else None
            write_stream(runner.video_vae, runner.gen_video, audio, runner.input_info.save_result_path, stream_times)
            return {"video": None, "audio": None}

        modes = ["fp16", "fp8", "fp8_stream"]
        cases = [(mode, steps, item) for mode in modes for steps in [4, 2] for item in items]
        if args.case_local:
            cases = [(mode, steps, item) for steps in [4, 2] for item in items for mode in modes]
        if rank == 0:
            (args.output / "request_order.json").write_text(
                json.dumps({"case_local": args.case_local, "cases": [{"mode": mode, "steps": steps, "id": item["id"]} for mode, steps, item in cases]}, indent=2) + "\n"
            )
        for mode, steps, item in cases:
            pipe.runner.video_vae.decoder = decoder if mode == "fp16" else fp8_decoder
            pipe.runner.video_vae.decode = defer_decode if mode == "fp8_stream" else original_decode
            pipe.runner.process_images_after_vae_decoder = stream_save if mode == "fp8_stream" else original_save
            with pipe.config.temporarily_unlocked():
                pipe.config["infer_steps"] = steps
            pipe.runner.scheduler = MiniMaxH3Scheduler(pipe.config)
            pipe.runner.model.set_scheduler(pipe.runner.scheduler)
            pipe.runner.model.transformer_infer._adaln_cache, pipe.runner.model.transformer_infer._norm_out_cache = load_persistent_adaln_cache(pipe.config, "cuda")
            label = "HHHH" if steps == 4 else "HH"
            key = f"{label}/{item['id']}"
            active.update(key=key, verify=mode == "fp8_stream")
            folder = args.output / mode / label / item["id"]
            folder.mkdir(parents=True, exist_ok=True)
            inputs = {"task": item["task"], "prompt": item["prompt"], "seed": 0, "size": item["size"], "num_frames": item["num_frames"]}
            inputs.update({key: value["path"] for key, value in item["inputs"].items()})
            observer.reset()
            stage(f"{mode}/{key}/warmup_generate")
            pipe.generate(save_result_path=str(folder / "warmup.mp4"), **inputs)
            stage(f"{mode}/{key}/warmup_sync")
            torch.cuda.synchronize()
            stage(f"{mode}/{key}/warmup_barrier")
            dist.barrier()
            active["verify"] = False
            repeats = 3 if item["id"] == "T01_P1" else 1
            values = []
            for repeat in range(repeats):
                stage(f"{mode}/{key}/{repeat}/query_before")
                before = query_gpu_boundary() if rank == 0 else None
                stage(f"{mode}/{key}/{repeat}/query_before_done")
                observer.reset()
                profiles.clear()
                stream_times.clear()
                torch.cuda.reset_peak_memory_stats()
                dist.barrier()
                stage(f"{mode}/{key}/{repeat}/generate")
                started = time.perf_counter()
                pipe.generate(save_result_path=str(folder / f"measured_{repeat}.mp4"), **inputs)
                stage(f"{mode}/{key}/{repeat}/cuda_sync")
                torch.cuda.synchronize()
                wall = time.perf_counter() - started
                stage(f"{mode}/{key}/{repeat}/query_after")
                after = query_gpu_boundary() if rank == 0 else None
                stage(f"{mode}/{key}/{repeat}/query_after_done")
                local = {"wall_s": wall, "profiles": dict(profiles), "stream_timings": dict(stream_times), "steps": observer.export(), "peak_gib": torch.cuda.max_memory_allocated() / 2**30}
                ranks = [None] * args.sp
                stage(f"{mode}/{key}/{repeat}/allgather")
                dist.all_gather_object(ranks, local)
                stage(f"{mode}/{key}/{repeat}/allgather_done")
                failure = [None]
                if rank == 0:
                    try:
                        resource = boundary_verdict(before, after, set(pids))
                        assert resource["boundary_checks_pass"], resource
                        stage(f"{mode}/{key}/{repeat}/finals_cpu")
                        finals = tuple(value.cpu() for value in observer.finals)
                        stage(f"{mode}/{key}/{repeat}/finals_cpu_done")
                        if mode == "fp16" and repeat == 0:
                            refs[key] = finals
                            if args.sp == 1 and steps == 4:
                                frozen = torch.load(WORK / "stage1/baseline" / item["id"] / "seed_0/latents.pt", weights_only=True, map_location="cpu")
                                assert all(torch.equal(finals[index], frozen[name]) for index, name in enumerate(["video", "audio"]))
                        regression = {
                            name: {"equal": torch.equal(finals[index], refs[key][index]), "max_abs_diff": float((finals[index] - refs[key][index]).abs().max())}
                            for index, name in enumerate(["video", "audio"])
                        }
                        (folder / f"regression_{repeat}.json").write_text(json.dumps(regression, indent=2) + "\n")
                        if not all(value["equal"] for value in regression.values()):
                            torch.save({"actual": finals, "reference": refs[key]}, folder / f"regression_conflict_{repeat}.pt")
                        assert all(value["equal"] for value in regression.values()), regression
                        values.append({"wall_s": max(value["wall_s"] for value in ranks), "ranks": ranks, "resource": resource, "dit_latent_regression": regression})
                    except Exception:
                        failure[0] = traceback.format_exc()
                dist.broadcast_object_list(failure, src=0)
                if failure[0] is not None:
                    raise RuntimeError(failure[0])
            if rank == 0:
                result = {
                    "mode": mode,
                    "steps": label,
                    "id": item["id"],
                    "seed": 0,
                    "sp": args.sp,
                    "hardware": f"{args.sp}xRTX5090",
                    "n_prompt_seed_pairs": 1,
                    "n_requests": repeats,
                    "median_wall_s": sorted(value["wall_s"] for value in values)[repeats // 2],
                    "requests": values,
                    "stream_validation": validations.get(key) if mode == "fp8_stream" else None,
                }
                (folder / "metrics.json").write_text(json.dumps(result, indent=2) + "\n")
                results.append(result)
                (args.output / "report.json").write_text(json.dumps(results, indent=2) + "\n")
                print("STACKED_REQUEST", args.sp, mode, label, item["id"], result["median_wall_s"], flush=True)
        observer.detach()
    if rank == 0:
        (args.output / "report.json").write_text(json.dumps(results, indent=2) + "\n")
        if args.workload_record:
            torch.cuda.synchronize()
            record = json.loads(args.launch_record.read_text())
            record.update(end=time.monotonic(), scope="All complete requests, pipeline close, media saves and CUDA synchronization; interpreter teardown separate")
            args.workload_record.write_text(json.dumps(record, indent=2) + "\n")
    time.sleep(4)


if __name__ == "__main__":
    main()
