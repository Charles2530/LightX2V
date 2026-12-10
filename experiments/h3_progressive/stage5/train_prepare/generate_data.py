"""Capture real four-step teacher and two-step student states; no optimization."""

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
WORK = ROOT / "experiments/h3_progressive"
HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "tools/h3_5090"), str(WORK / "stage5/frontier"), str(WORK / "eval")]
from run_formal import configure_environment, install_research_patches

configure_environment()
import torch
from check_split import check
from request_measurement import H3RequestObservation
from schedule import ExactScheduler, exact_cache


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--student", choices=["HH_a", "HH_b", "HH_c"], required=True, help="Pass the selected best two-step subset after E screening")
    parser.add_argument("--prompts", type=Path, default=HERE / "training_prompts.txt")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--frames", type=int, choices=[124, 243], default=124)
    parser.add_argument("--limit", type=int, default=50)
    parser.add_argument("--launch-record", type=Path)
    parser.add_argument("--workload-record", type=Path)
    args = parser.parse_args()
    from lightx2v import LightX2VPipeline
    from lightx2v.models.networks.minimax_h3.adaln_cache import load_persistent_adaln_cache
    from lightx2v.models.schedulers.minimax_h3.scheduler import MiniMaxH3Scheduler

    split = check(WORK / "eval_set.json", args.prompts)
    if split["overlaps"]:
        raise ValueError("Training/eval normalized prompt overlap")
    prompts = [line.strip() for line in args.prompts.read_text().splitlines() if line.strip()][: args.limit]
    if len(prompts) != args.limit:
        raise ValueError("Insufficient training prompts")
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "training_split_check.json").write_text(json.dumps(split, indent=2) + "\n")
    config = json.loads((WORK / "stage1/baseline/config.json").read_text())
    config.pop("device_mesh", None)
    config.update(changing_resolution=False, warmup=False)
    definitions = json.loads((WORK / "stage5/frontier/variants.json").read_text())
    install_research_patches(config, args.output)
    rows = []
    with LightX2VPipeline(config) as pipe:
        runner = pipe.runner
        observation = H3RequestObservation(runner)
        # Trajectory data does not need RGB decoding or AV encoding. The full
        # teacher/student DiT paths still execute unchanged.
        runner.run_vae_decoder = lambda video, audio: (None, None)
        runner.process_images_after_vae_decoder = lambda: {"video": None, "audio": None}
        infer = runner.model.infer
        states = []
        capture_velocity = False

        def record(inputs):
            scheduler = runner.scheduler
            if capture_velocity and scheduler.step_index == 0:
                payload["prompt_embeds"] = inputs["text_encoder_output"]["prompt_embeds"].detach().cpu().clone()
                payload["layout"] = {key: getattr(scheduler.layout, key).detach().cpu().clone() for key in ["position_ids", "token_tags", "video_indices", "audio_indices", "text_indices"]}
            state = {
                "step": scheduler.step_index,
                "video_sigma": float(scheduler.video_sigmas[scheduler.step_index]),
                "audio_sigma": float(scheduler.audio_sigmas[scheduler.step_index]),
                "video": scheduler.video_latents.detach().cpu().clone(),
                "audio": scheduler.audio_latents.detach().cpu().clone(),
            }
            result = infer(inputs)
            if capture_velocity:
                state["video_velocity"] = scheduler.video_noise_pred.detach().cpu().clone()
                state["audio_velocity"] = scheduler.audio_noise_pred.detach().cpu().clone()
            states.append(state)
            return result

        runner.model.infer = record
        for index, prompt in enumerate(prompts):
            path = args.output / f"sample_{index:03d}.pt"
            if path.exists() and path.with_suffix(".json").exists():
                existing = json.loads(path.with_suffix(".json").read_text())
                if existing["frames"] != args.frames or existing["student"] != args.student:
                    raise ValueError("Existing trajectory uses different frames or student; choose a separate output directory")
                rows.append(existing)
                continue
            seed = 50000 + index
            started = time.perf_counter()
            payload = {"prompt": prompt, "seed": seed, "frames": args.frames, "size": [768, 1344], "student": args.student}
            for teacher in [True, False]:
                with pipe.config.temporarily_unlocked():
                    pipe.config["infer_steps"] = 4 if teacher else 2
                    if teacher:
                        pipe.config.pop("cr_stage5_indices", None)
                    else:
                        pipe.config.update(definitions[args.student])
                scheduler = (MiniMaxH3Scheduler if teacher else ExactScheduler)(pipe.config)
                runner.scheduler = scheduler
                runner.model.set_scheduler(scheduler)
                cache, norm = load_persistent_adaln_cache(pipe.config, "cuda") if teacher else exact_cache(pipe.config, scheduler)
                runner.model.transformer_infer._adaln_cache = cache
                runner.model.transformer_infer._norm_out_cache = norm
                states.clear()
                capture_velocity = teacher
                observation.reset()
                pipe.generate(task="t2av", prompt=prompt, seed=seed, num_frames=args.frames, size=[768, 1344], save_result_path="")
                torch.cuda.synchronize()
                payload["teacher" if teacher else "student_states"] = list(states)
                if teacher:
                    payload["teacher_final"] = {key: value.cpu() for key, value in zip(["video", "audio"], observation.finals)}
            torch.save(payload, path)
            metadata = {
                "index": index,
                "seed": seed,
                "frames": args.frames,
                "student": args.student,
                "generation_wall_s": time.perf_counter() - started,
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "teacher_steps": 4,
                "student_states": 2,
                "training_steps": 0,
                "includes_rgb": False,
            }
            path.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
            rows.append(metadata)
            print("D1_DATA", index, metadata["generation_wall_s"], metadata["bytes"], flush=True)
        observation.detach()
    summary = {
        "generated": len(rows),
        "frames": args.frames,
        "student": args.student,
        "training_steps": 0,
        "total_bytes": sum(row["bytes"] for row in rows),
        "mean_seconds_per_trajectory": sum(row["generation_wall_s"] for row in rows) / len(rows),
    }
    summary["estimates"] = {
        str(count): {
            "seconds": summary["mean_seconds_per_trajectory"] * count,
            "bytes": summary["total_bytes"] / len(rows) * count,
            "basis": "linear extrapolation from measured trajectories; excludes model load, no hardware scaling assumed",
        }
        for count in [500, 2000]
    }
    (args.output / "report.json").write_text(json.dumps(summary, indent=2) + "\n")
    if args.workload_record:
        torch.cuda.synchronize()
        record = json.loads(args.launch_record.read_text())
        record.update(end=time.monotonic(), scope="D1 teacher/student trajectory generation through pipeline close, disk writes and final CUDA synchronization")
        temporary = args.workload_record.with_name(args.workload_record.name + ".tmp")
        temporary.write_text(json.dumps(record, indent=2) + "\n")
        temporary.replace(args.workload_record)
        time.sleep(4)


if __name__ == "__main__":
    main()
