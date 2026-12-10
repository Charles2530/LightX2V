"""Reuse original configuration-matched T04 seed0 after parameters freeze; no new branch."""

import shutil

import torch
from common import OLD, WORK, write

assert (WORK / "frozen_parameters.json").exists()
p = OLD / "T04_TEXT/dense_drafts.pt"
out = WORK / "trajectories/T04_TEXT/seed_0"
out.mkdir(parents=True, exist_ok=True)
if not (out / "trajectory.pt").exists():
    t = torch.load(p, weights_only=True, map_location="cpu")
    g = t["geometry"]
    cv = g["num_condition_video_rows"]
    v = dict(
        geometry=g,
        request=t["request"],
        drafts=torch.stack([s["video"][cv:] for s in t["snapshots"]]),
        xt_video=torch.stack([s["xt_video"] for s in t["snapshots"]]),
        xt_audio=torch.stack([s["xt_audio"] for s in t["snapshots"]]),
        draft_audio=torch.stack([s["audio"] for s in t["snapshots"]]),
        condition=t["snapshots"][0]["video"][:cv],
        sigmas=[s["sigma_video"] for s in t["snapshots"]],
        classification="normal dense4step, reused original",
        source=str(p),
    )
    torch.save(v, out / "trajectory.pt")
    shutil.copy2(OLD / "T04_TEXT/dense_control.mp4", out / "video.mp4")
    write(out / "metadata.json", dict(reused=True, source=str(p), split="test", steps=[1, 2, 3, 4], drafts_shape=list(v["drafts"].shape), sigmas=v["sigmas"]))
print("REUSED_T04_AFTER_FREEZE", flush=True)
