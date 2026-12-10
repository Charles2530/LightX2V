"""Equal-budget direct, repair and three-action oracle replay on a fixed trajectory."""

import json

import numpy as np
import torch
from analyze_predictors import save_job
from common import SCENES, WORK, csv_rows, write
from replay_core import replay
from scipy.stats import rankdata


def main():
    table = []
    curves = []
    actions = []
    splits = []
    errors = json.loads((WORK / "predictor_errors.json").read_text())
    for si, scene in enumerate(SCENES):
        train = SCENES[(si + 1) % 3]
        cal = SCENES[(si + 2) % 3]
        splits.append(
            {
                "train": [train],
                "validation": [cal],
                "test": [scene],
                "unit": "entire video/prompt",
                "seed": 0,
            }
        )
        folder = WORK / "data" / scene
        drafts = np.load(folder / "drafts_raw.npy")
        condition = np.load(folder / "condition_rows.npy")
        audio = np.load(folder / "dense_audio.npz")["audio"]
        initial = np.load(folder / "initial_noise.npy")
        geom = json.loads((folder / "geometry.json").read_text())
        shape = (geom["num_latent_frames"], 24, 42)
        steps = [dict(np.load(folder / f"k{k}.npz")) for k in [1, 2, 3]]
        masks = dict(np.load(folder / "regions.npz"))
        choices = {}
        for k in [1, 2, 3]:
            candidates = [
                r
                for r in errors
                if r["scene"] == cal
                and r["k"] == k
                and r["selection"] == "region"
                and r["region"] == "all"
                and r["predictor"] not in ["direct", "oracle"]
                and not any(s in r["predictor"] for s in ["random", "shuffled", "wrong", "reference"])
            ]
            # Held-out-video selection; never optimize using test video labels.
            choices[k] = min(candidates, key=lambda r: r["squared_error_mean"])["predictor"]
        methods = {
            "A_S_direct": "direct",
            "B_R_direct": "direct",
            "C_R_oracle": "oracle",
            "D_R_context": "selected",
            "E_three_oracle": "three",
        }
        # Strong controls: hold the score/sets fixed and change residual context only.
        for name in [
            "residual_uniform",
            "residual_distance",
            "residual_random",
            "residual_shuffled",
            "residual_wrong_temporal",
        ]:
            methods["D_R_" + name] = name
        for budget in [0.3, 0.5]:
            for method, predictor in methods.items():
                modified = []
                action_by_step = []
                thresholds = []
                for k, d in enumerate(steps, 1):
                    dd = dict(d)
                    chosen = choices[k] if predictor == "selected" else predictor
                    if chosen == "oracle":
                        z = d["mean"]
                        action = np.full(len(z), 2, np.int8)
                    elif chosen == "direct":
                        z = drafts[k - 1]
                        action = np.ones(len(z), np.int8)
                    elif chosen == "three":
                        calibration = np.load(WORK / "data" / cal / f"k{k}.npz")
                        bcut = float(np.quantile(calibration["B"], 0.5))
                        # V-rank cutoff transferred from held-out calibration; all current V are oracle.
                        vrank = rankdata(d["V"]) / len(d["V"])
                        eligible = vrank <= 0.6
                        repair = d["B"] >= bcut
                        z = drafts[k - 1].copy()
                        z[repair] = d["mean"][repair]
                        action = np.where(repair, 2, 1).astype(np.int8)
                        dd["S"] = d["V"]
                        dd["_eligible"] = eligible
                        thresholds.append(
                            {
                                "k": k,
                                "calibration_scene": cal,
                                "B_cutoff": bcut,
                                "V_percentile_cutoff": 0.6,
                                "test_adaptive_oracle_V_ranks": True,
                            }
                        )
                    else:
                        if k == 1 and chosen.startswith("residual_"):
                            z = drafts[k - 1]
                            action = np.ones(len(z), np.int8)
                        else:
                            z = np.load(folder / f"predictors_k{k}" / f"{chosen}.npz")["z"]
                            action = np.full(len(z), 2, np.int8)
                    if predictor != "three":
                        dd["S"] = d["S"] if method == "A_S_direct" else d["R"]
                    dd["mean"] = z
                    modified.append(dd)
                    action_by_step.append(action)
                # Core D uses its S channel for scores and its mean channel for committed values.
                z, frozen, when, curve, contexts, error = replay(scene, budget, "D_S_mean", drafts, modified, shape, initial)
                action = np.zeros(len(frozen), np.int8)
                for k in [1, 2, 3]:
                    at = when == k
                    action[at] = action_by_step[k - 1][at]
                    if predictor == "three":
                        assert np.all(rankdata(steps[k - 1]["V"])[at] / len(frozen) <= 0.6), "insufficient low-V budget"
                tag = f"replay_{int(budget * 100)}_{method}"
                for row in curve:
                    row.update(method=method)
                save_job(
                    scene,
                    tag,
                    np.r_[condition, z],
                    audio,
                    {
                        "classification": "oracle replay",
                        "phase": "replay",
                        "method": method,
                        "predictor": predictor,
                        "target_budget": budget,
                        "actual_fraction": float(frozen.mean()),
                        "curve": curve,
                        "selection_analysis_only": True,
                        "oracle_upper_bound": predictor in ["oracle", "three"],
                        "context_choices": choices,
                        "thresholds": thresholds,
                        "support": "stride2 nearest1024/current sigma epsilon0;active dense unchanged",
                        "speedup": None,
                    },
                )
                state = {
                    "frozen": torch.from_numpy(frozen),
                    "freeze_at": torch.from_numpy(when),
                    "action": torch.from_numpy(action),
                    "contexts": contexts,
                }
                torch.save(state, WORK / "jobs" / scene / tag / "replay_state.pt")
                curves.extend(curve)
                for region, mask in masks.items():
                    den = float(steps[0]["denominator"])
                    table.append(
                        {
                            "classification": "oracle replay",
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
                            "direct": float((action[mask] == 1).mean()),
                            "repair": float((action[mask] == 2).mean()),
                            "active": float((action[mask] == 0).mean()),
                        }
                    )
                print("REPLAY_READY", scene, budget, method, choices, flush=True)
    write(WORK / "replay_latent.json", table)
    csv_rows(WORK / "replay_latent.csv", table)
    write(WORK / "replay_curves.json", curves)
    csv_rows(WORK / "replay_curves.csv", curves)
    write(WORK / "action_ratios.json", actions)
    csv_rows(WORK / "action_ratios.csv", actions)
    write(WORK / "splits.json", splits)
    print("REPLAYS_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
