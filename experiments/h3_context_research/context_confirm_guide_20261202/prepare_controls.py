"""Held-out same5% first-decision content comparison; labels only fill uncommitted dense rows."""

import numpy as np
import torch
from common import SPLITS, WORK, region_masks, write


def main():
    torch.set_num_threads(8)
    assert (WORK / "frozen_parameters.json").exists()
    for scene in SPLITS["test"]:
        seed = 0
        tr = torch.load(WORK / "trajectories" / scene / f"seed_{seed}/trajectory.pt", weights_only=True)
        key = scene + "_seed0"
        g = tr["geometry"]
        shape = (g["num_latent_frames"], 24, 42)
        n = len(tr["drafts"][0])
        data = np.load(WORK / "analysis" / scene / "seed_0/k1.npz")
        bg = region_masks(scene, shape)["background"]
        eligible = np.flatnonzero(bg)
        score = data["match_similarity"]
        ids = eligible[np.argsort(score[eligible], kind="stable")[: int(0.05 * n)]]
        chosen = np.zeros(n, bool)
        chosen[ids] = True
        out = WORK / "quality_data" / key
        out.mkdir(parents=True, exist_ok=True)
        write(out / "geometry.json", g)
        for method in ["A0", "A2_same025", "A2_local025", "A3", "A4", "A5"]:
            folder = WORK / "jobs" / key / f"first_fixed_{method}"
            folder.mkdir(parents=True, exist_ok=True)
            value = tr["drafts"][3].clone()
            value[chosen] = torch.from_numpy(data[method][chosen])
            video = torch.cat([tr["condition"], value])
            if not (folder / "latents.pt").exists():
                torch.save(dict(video=video, audio=tr["draft_audio"][3]), folder / "latents.pt")
            if not (folder / "replay_state.pt").exists():
                torch.save(dict(frozen=torch.from_numpy(chosen)), folder / "replay_state.pt")
            write(
                folder / "job.json",
                dict(
                    scene=key,
                    prompt_id=scene,
                    seed=seed,
                    tag=folder.name,
                    phase="replay",
                    method=method,
                    k=1,
                    classification="oracle replay: common visible similarity5%full mask; offline content comparison; not real speed or safety claim",
                ),
            )
    print("HELDOUT_FIXED_CONTROLS_PREPARED", flush=True)


if __name__ == "__main__":
    main()
