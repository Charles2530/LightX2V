"""Held-out residual predictions on oracle masks; no online risk or speed claim."""

import json

import numpy as np
import torch
from analyze_predictors import save_job
from common import SCENES, WORK, csv_rows, quadrants, write
from replay_core import replay


def main():
    results = []
    actions = []
    curves = []
    for scene in SCENES:
        f = WORK / "data" / scene
        drafts = np.load(f / "drafts_raw.npy")
        condition = np.load(f / "condition_rows.npy")
        audio = np.load(f / "dense_audio.npz")["audio"]
        initial = np.load(f / "initial_noise.npy")
        geom = json.loads((f / "geometry.json").read_text())
        shape = (geom["num_latent_frames"], 24, 42)
        steps = [dict(np.load(f / f"k{k}.npz")) for k in [1, 2, 3]]
        masks = dict(np.load(f / "regions.npz"))
        for predictor in [
            "head_v1",
            "head_v2",
            "head_v2_shuffled",
            "head_v2_random",
            "head_v2_wrongtime",
        ]:
            predicted = [np.load(f / f"predictors_k{k}" / f"{predictor}.npz")["z"] for k in [1, 2, 3]]
            for k in [1, 2, 3]:
                mask = quadrants(steps[k - 1]["S"], steps[k - 1]["V"], True)["S_high_V_low"]
                z = drafts[-1].copy()
                z[mask] = predicted[k - 1][mask]
                save_job(
                    scene,
                    f"quadrant_k{k}_{predictor}",
                    np.r_[condition, z],
                    audio,
                    {
                        "classification": "held-out-video predictor / dense oracle analysis",
                        "phase": "submission",
                        "k": k,
                        "selection": "S_high_V_low",
                        "predictor": predictor,
                        "selected_tokens": int(mask.sum()),
                        "selected_fraction": float(mask.mean()),
                        "selection_analysis_only": True,
                        "predictor_decision_inputs_only": True,
                    },
                )
            for budget in [0.3, 0.5]:
                modified = [dict(d, S=d["R"], mean=z) for d, z in zip(steps, predicted)]
                z, frozen, when, curve, contexts, error = replay(scene, budget, "D_S_mean", drafts, modified, shape, initial)
                method = "H_R_" + predictor
                tag = f"replay_{int(budget * 100)}_{method}"
                for row in curve:
                    row.update(method=method)
                curves.extend(curve)
                action = np.where(frozen, 2, 0).astype(np.int8)
                save_job(
                    scene,
                    tag,
                    np.r_[condition, z],
                    audio,
                    {
                        "classification": "oracle replay with held-out-video predictions",
                        "phase": "replay",
                        "method": method,
                        "predictor": predictor,
                        "target_budget": budget,
                        "actual_fraction": float(frozen.mean()),
                        "curve": curve,
                        "selection_analysis_only": True,
                        "predictor_decision_inputs_only": True,
                        "speedup": None,
                    },
                )
                torch.save(
                    {
                        "frozen": torch.from_numpy(frozen),
                        "freeze_at": torch.from_numpy(when),
                        "action": torch.from_numpy(action),
                        "contexts": contexts,
                    },
                    WORK / "jobs" / scene / tag / "replay_state.pt",
                )
                for region, mask in masks.items():
                    den = float(steps[0]["denominator"])
                    results.append(
                        {
                            "classification": "oracle replay with held-out-video predictions",
                            "scene": scene,
                            "method": method,
                            "target_budget": budget,
                            "actual_fraction": float(frozen.mean()),
                            "region": region,
                            "tokens": int(mask.sum()),
                            "latent_error": float(error[mask].mean() / den),
                            "latent_L2": float(np.sqrt(error[mask] / den).mean()),
                        }
                    )
                    actions.append(
                        {
                            "scene": scene,
                            "method": method,
                            "budget": budget,
                            "region": region,
                            "tokens": int(mask.sum()),
                            "direct": 0.0,
                            "repair": float(frozen[mask].mean()),
                            "active": float((~frozen[mask]).mean()),
                        }
                    )
    for stem, rows in [
        ("head_replay_latent", results),
        ("head_action_ratios", actions),
        ("head_replay_curves", curves),
    ]:
        write(WORK / f"{stem}.json", rows)
        csv_rows(WORK / f"{stem}.csv", rows)
    print("HEAD_REPLAYS_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
