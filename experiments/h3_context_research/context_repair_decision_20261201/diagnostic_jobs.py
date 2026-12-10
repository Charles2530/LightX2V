"""Pure k2 draft/mean/context decodes for six fixed-region residual diagnostics."""

import json

import numpy as np
import torch
from common import SCENES, WORK, write


def main():
    choices = json.loads((WORK / "predictor_choices.json").read_text())
    for scene in SCENES:
        f = WORK / "data" / scene
        c = np.load(f / "condition_rows.npy")
        audio = np.load(f / "dense_audio.npz")["audio"]
        choice = next(r for r in choices if r["scene"] == scene)
        for label, name in [
            ("draft", "direct"),
            ("mean", "oracle"),
            ("analytic", choice["analytic"][1]),
            ("ridge", choice["learned"][1]),
        ]:
            folder = WORK / "jobs" / scene / f"diagnostic_k2_{label}"
            folder.mkdir(exist_ok=True)
            z = np.load(f / "predictions_k2" / f"{name}.npy")
            torch.save(
                {
                    "video": torch.from_numpy(np.r_[c, z].astype(np.float32)),
                    "audio": torch.from_numpy(audio),
                },
                folder / "latents.pt",
            )
            write(
                folder / "job.json",
                {
                    "scene": scene,
                    "tag": folder.name,
                    "phase": "diagnostic",
                    "classification": "dense oracle analysis",
                    "k": 2,
                    "method": label,
                    "predictor": name,
                    "audio": "dense final fixed",
                    "note": "whole target video replaced by this step draft/mean/predictor; no selection mask",
                },
            )
    print("DIAGNOSTIC_JOBS_COMPLETE12", flush=True)


if __name__ == "__main__":
    main()
