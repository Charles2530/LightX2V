"""Prepare independent same-mask first-step decode controls and realclosed-loopmedia evaluation."""

import os

import numpy as np
import torch
from common import SEEDS, SPLITS, WORK, write


def main():
    torch.set_num_threads(8)
    for split in ["train", "test"]:
        for scene in ["I02_FACE", "F01_CLAP"] if split == "train" else SPLITS["test"]:
            for seed in [0] if split == "train" else SEEDS:
                traj = WORK / "trajectories" / scene / f"seed_{seed}/trajectory.pt"
                if not traj.exists():
                    continue
                t = torch.load(traj, weights_only=True, map_location="cpu")
                key = scene + f"_seed{seed}"
                g = t["geometry"]
                n = len(t["drafts"][0])
                shape = (g["num_latent_frames"], 24, 42)
                folder = WORK / "quality_data" / key
                folder.mkdir(parents=True, exist_ok=True)
                write(folder / "geometry.json", g)
                jobs = WORK / "jobs" / key
                jobs.mkdir(parents=True, exist_ok=True)
                dense = jobs / "dense"
                dense.mkdir(exist_ok=True)
                src = WORK / "closed/point1" / scene / f"seed_{seed}" / "dense_measured0/video.mp4" if split == "test" else traj.parent / "video.mp4"
                if src.exists() and not (dense / "video.mp4").exists():
                    os.link(src, dense / "video.mp4")
                if (dense / "video.mp4").exists():
                    write(
                        dense / "job.json",
                        {
                            "scene": key,
                            "prompt_id": scene,
                            "seed": seed,
                            "tag": "dense",
                            "phase": "online" if split == "test" else "baseline",
                            "method": "dense",
                            "classification": "real inference" if split == "test" else "normal dense reference",
                        },
                    )
                    write(dense / "decode.json", {"frames": g["num_frames"]})
                if split == "train":
                    for method in ["HHH", "freeze", "first", "guide", "joint"]:
                        actual = WORK / "closed/point1" / scene / f"seed_{seed}" / f"{method}_measured0/video.mp4"
                        if actual.exists():
                            dest = jobs / method
                            dest.mkdir(exist_ok=True)
                            if not (dest / "video.mp4").exists():
                                os.link(actual, dest / "video.mp4")
                            write(
                                dest / "job.json",
                                dict(
                                    scene=key,
                                    prompt_id=scene,
                                    seed=seed,
                                    tag=method,
                                    phase="online",
                                    method=method,
                                    point=1,
                                    classification="real inference diagnostic; training prompt; one measured run, not heldout speed evidence",
                                ),
                            )
                            write(dest / "decode.json", dict(frames=g["num_frames"]))
                if split == "train":
                    data = np.load(WORK / "analysis" / scene / f"seed_{seed}" / "k1.npz")
                    bg = np.broadcast_to(((np.arange(42)[None, :] < 10) | (np.arange(42)[None, :] >= 34)), shape).reshape(-1)
                    ids = np.flatnonzero(bg)
                    score = data["match_similarity"]
                    ids = ids[np.argsort(score[ids], kind="stable")[: int(0.05 * n)]]
                    selected = np.zeros(n, bool)
                    selected[ids] = True
                    for method in ["A0", "A2_same025", "A2_local025", "A3", "A4", "A5"]:
                        dest = jobs / ("first_" + method)
                        dest.mkdir(exist_ok=True)
                        video = torch.cat([t["condition"], t["drafts"][3].clone()])
                        video[len(t["condition"]) :][selected] = torch.from_numpy(data[method][selected])
                        torch.save({"video": video, "audio": t["draft_audio"][3]}, dest / "latents.pt")
                        torch.save({"frozen": torch.from_numpy(selected)}, dest / "replay_state.pt")
                        write(
                            dest / "job.json",
                            {
                                "scene": key,
                                "prompt_id": scene,
                                "seed": seed,
                                "tag": dest.name,
                                "phase": "replay",
                                "method": method,
                                "classification": "oracle replay fixed5%full-video background mask chosen by visible firststepreference similarity; notreal speed",
                                "k": 1,
                            },
                        )
                else:
                    for point in [0, 1, 2]:
                        for method in ["HHH", "freeze", "first", "verify", "guide", "joint"]:
                            src = WORK / "closed" / f"point{point}" / scene / f"seed_{seed}" / f"{method}_measured0/video.mp4"
                            if not src.exists():
                                continue
                            name = method if point == 1 else f"{method}_p{point}"
                            dest = jobs / name
                            dest.mkdir(exist_ok=True)
                            if not (dest / "video.mp4").exists():
                                os.link(src, dest / "video.mp4")
                            write(
                                dest / "job.json",
                                {"scene": key, "prompt_id": scene, "seed": seed, "tag": name, "phase": "online", "method": method, "point": point, "classification": "real inference"},
                            )
                            write(dest / "decode.json", {"frames": g["num_frames"]})


if __name__ == "__main__":
    main()
