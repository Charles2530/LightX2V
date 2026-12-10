"""Decode matched third-forward drafts for mouth/hand diagnosis; not completed inference output."""

import json

import torch
from candidates import predict, raw_features
from common import WORK, write


def main():
    torch.set_num_threads(8)
    models = torch.load(WORK / "models_k3.pt", weights_only=False)
    params = json.loads((WORK / "frozen_parameters.json").read_text())
    key = f"{params['guide_group']}_beta{params['guide_beta']}_"
    for scene in ["I02_FACE", "F01_CLAP"]:
        pair = torch.load(WORK / "pilot" / scene / "native/paired.pt", weights_only=True)
        tr = torch.load(WORK / "trajectories" / scene / "seed_0/trajectory.pt", weights_only=True)
        ids = pair["active_ids"]
        history = [tr["drafts"][0], tr["drafts"][1], tr["drafts"][1].clone()]
        history[2][ids] = pair["base"]
        history[2][pair["frozen"]] = pair.get("committed_rows", tr["drafts"][1])[pair["frozen"]]
        values = {
            "C0": pair["base"],
            "C1": history[2][ids] + predict(raw_features(history, 3, tr["condition"], pair["grid"], "A3"), models["A3"])[ids],
            "C2": history[2][ids] + predict(raw_features(history, 3, tr["condition"], pair["grid"], "A4"), models["A4"])[ids],
        }
        for mode in ["B1", "B2", "B3", "B4"]:
            values[mode] = pair.get(key + mode, pair["base"])
        for method, value in values.items():
            folder = WORK / "jobs" / (scene + "_seed0") / ("draft3_" + method)
            folder.mkdir(exist_ok=True, parents=True)
            full = history[2].clone()
            full[ids] = value
            torch.save(dict(video=torch.cat([tr["condition"], full]), audio=tr["draft_audio"][3]), folder / "latents.pt")
            torch.save(dict(frozen=torch.ones(len(full), dtype=torch.bool)), folder / "replay_state.pt")
            write(
                folder / "job.json",
                dict(
                    scene=scene + "_seed0",
                    prompt_id=scene,
                    seed=0,
                    tag=folder.name,
                    phase="replay",
                    method=method,
                    k=3,
                    classification="paired forward3 clean draft decode; sameS/U/budget, frozen committed d2; not final real inference; dense audio for visual diagnosis",
                ),
            )
    print("PILOT_QUALITY_PREPARED", flush=True)


if __name__ == "__main__":
    main()
