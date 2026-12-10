"""Capture normal deterministic4step states, never generate new stochastic branches."""

import argparse
import json
import time
import types

from common import OLD, SEEDS, SPLITS, WORK, request, write

from runtime import LightX2VPipeline, MiniMaxH3Scheduler, torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--splits", nargs="+", default=["train", "calibration"])
    a = p.parse_args()
    torch.set_num_threads(8)
    torch.set_grad_enabled(False)
    if "test" in a.splits:
        assert (WORK / "frozen_parameters.json").exists()
    config = json.loads((WORK / "config.json").read_text())
    config.update(token_saturation=False, token_saturation_oracle_dir=None)
    with LightX2VPipeline(config) as pipe:
        runner = pipe.runner
        for split in a.splits:
            for scene in SPLITS[split]:
                for seed in SEEDS:
                    folder = WORK / "trajectories" / scene / f"seed_{seed}"
                    folder.mkdir(parents=True, exist_ok=True)
                    if (folder / "trajectory.pt").exists():
                        continue
                    scheduler = MiniMaxH3Scheduler(pipe.config)
                    runner.scheduler = scheduler
                    runner.model.set_scheduler(scheduler)
                    # Conditioning prefix is observable before generation; align old scenes without future labels.
                    prefix = None
                    if seed == 0 and scene in ["I02_FACE", "F01_CLAP", "T04_TEXT"]:
                        if scene == "T04_TEXT":
                            prefix = torch.empty(0, 96, device="cuda")
                        else:
                            prefix = torch.load(OLD / scene / "dense_drafts.pt", map_location="cpu", weights_only=True)["snapshots"][0]["video"][: 1008 if scene == "I02_FACE" else 2016].to("cuda")
                    if prefix is not None:
                        prepare = scheduler.prepare

                        def aligned(self, *args, prepare=prepare, prefix=prefix, **kwargs):
                            prepare(*args, **kwargs)
                            self.video_latents[: self.num_condition_video_rows] = prefix

                        scheduler.prepare = types.MethodType(aligned, scheduler)
                    snapshots = []
                    post = scheduler.step_post

                    def capture(self, post=post):
                        cv = self.num_condition_video_rows
                        sv = self.video_sigmas[self.step_index]
                        sa = self.audio_sigmas[self.step_index]
                        snapshots.append(
                            {
                                "k": self.step_index + 1,
                                "sigma": float(sv),
                                "draft": (self.video_latents[cv:].float() + sv * self.video_noise_pred[cv:].float()).clone(),
                                "draft_audio": (self.audio_latents.float() + sa * self.audio_noise_pred.float()).clone(),
                                "xt_video": self.video_latents.clone(),
                                "xt_audio": self.audio_latents.clone(),
                            }
                        )
                        post()

                    scheduler.step_post = types.MethodType(capture, scheduler)
                    torch.cuda.synchronize()
                    started = time.perf_counter()
                    pipe.generate(**request(scene, seed), save_result_path=str(folder / "video.mp4"))
                    torch.cuda.synchronize()
                    geom = {
                        key: int(getattr(scheduler, key))
                        for key in ["num_frames", "height", "width", "num_latent_frames", "latent_height", "latent_width", "num_audio_latents", "num_condition_video_rows", "num_condition_audio_rows"]
                    }
                    cv = geom["num_condition_video_rows"]
                    value = {
                        "geometry": geom,
                        "request": request(scene, seed),
                        "drafts": torch.stack([x["draft"] for x in snapshots]).cpu(),
                        "draft_audio": torch.stack([x["draft_audio"] for x in snapshots]).cpu(),
                        "xt_video": torch.stack([x["xt_video"] for x in snapshots]).cpu(),
                        "xt_audio": torch.stack([x["xt_audio"] for x in snapshots]).cpu(),
                        "condition": snapshots[0]["xt_video"][:cv].cpu(),
                        "sigmas": [x["sigma"] for x in snapshots],
                        "classification": "normal dense4step",
                        "reference_alignment": prefix is not None,
                    }
                    assert len(snapshots) == 4 and [s["k"] for s in snapshots] == [1, 2, 3, 4]
                    torch.save(value, folder / "trajectory.pt")
                    write(
                        folder / "metadata.json",
                        {
                            "reused": False,
                            "request_s_including_observation": time.perf_counter() - started,
                            "speed_result": False,
                            "split": split,
                            "drafts_shape": list(value["drafts"].shape),
                            "sigmas": value["sigmas"],
                        },
                    )
                    print("DENSE_DONE", split, scene, seed, list(value["drafts"].shape), flush=True)


if __name__ == "__main__":
    main()
