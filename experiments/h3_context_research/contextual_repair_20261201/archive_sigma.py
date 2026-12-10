"""Reuse archived dense seeds1/2 for the same-decoder quality noise scale."""

import torch
from common import ROOT, SCENES, WORK, write


def main():
    for scene in SCENES:
        for seed in [1, 2]:
            source = ROOT / "experiments/h3_progressive/freeze_criteria_20261130/online" / scene / f"dense_seed{seed}/final_latents.pt"
            folder = WORK / "jobs" / scene / f"dense_seed{seed}"
            folder.mkdir(parents=True, exist_ok=True)
            if not (folder / "latents.pt").exists():
                torch.save(
                    torch.load(source, map_location="cpu", weights_only=True),
                    folder / "latents.pt",
                )
            write(
                folder / "job.json",
                {
                    "scene": scene,
                    "tag": f"dense_seed{seed}",
                    "classification": "dense oracle analysis",
                    "phase": "sigma_reference",
                    "method": "dense",
                    "seed": seed,
                    "source_saved_latents": str(source),
                    "new_DiT_forwards": 0,
                },
            )


if __name__ == "__main__":
    main()
