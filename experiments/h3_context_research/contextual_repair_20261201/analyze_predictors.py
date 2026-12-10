"""Compare direct/oracle/context submissions in fixed regions and disagreement sets."""

import json

import numpy as np
import torch
from common import SCENES, WORK, csv_rows, quadrants, write
from predictors import generate


def save_job(scene, tag, video, audio, meta):
    folder = WORK / "jobs" / scene / tag
    folder.mkdir(parents=True, exist_ok=True)
    if not (folder / "latents.pt").exists():
        torch.save(
            {
                "video": torch.from_numpy(video.astype(np.float32)),
                "audio": torch.from_numpy(audio),
            },
            folder / "latents.pt",
        )
    write(folder / "job.json", dict(scene=scene, tag=tag, **meta))


def main():
    torch.set_num_threads(4)
    rows = []
    gain = []
    for scene in SCENES:
        folder = WORK / "data" / scene
        drafts = np.load(folder / "drafts_raw.npy")
        condition = np.load(folder / "condition_rows.npy")
        audio = np.load(folder / "dense_audio.npz")["audio"]
        geom = json.loads((folder / "geometry.json").read_text())
        shape = (geom["num_latent_frames"], 24, 42)
        masks = dict(np.load(folder / "regions.npz"))
        dense = drafts[-1].astype(np.float64)
        save_job(
            scene,
            "dense",
            np.r_[condition, dense],
            audio,
            {
                "classification": "dense oracle analysis",
                "phase": "baseline",
                "method": "dense",
                "seed": 0,
            },
        )
        for k in [1, 2, 3]:
            data = np.load(folder / f"k{k}.npz")
            den = float(data["denominator"])
            oracle = data["mean"].astype(np.float64)
            pred = generate(drafts, k, shape, condition)
            pred["oracle"] = data["mean"]
            dest = folder / f"predictors_k{k}"
            dest.mkdir(exist_ok=True)
            quadrant = quadrants(data["S"], data["V"], True)["S_high_V_low"]
            np.savez_compressed(folder / f"k{k}_candidate_masks.npz", S_high_V_low=quadrant)
            for name, z in pred.items():
                np.savez_compressed(dest / f"{name}.npz", z=z, correction=z - drafts[k - 1])
                error_dense = np.square(z.astype(float) - dense).sum(1) / den
                error_mean = np.square(z.astype(float) - oracle).sum(1) / den
                for region, rm in masks.items():
                    for selection, mask in [
                        ("region", rm),
                        ("S_high_V_low", rm & quadrant),
                    ]:
                        n = int(mask.sum())
                        if not n:
                            continue
                        improvement = data["L"][mask] - error_dense[mask]
                        se = float(improvement.std(ddof=1) / np.sqrt(n)) if n > 1 else 0.0
                        row = {
                            "classification": "dense oracle analysis",
                            "scene": scene,
                            "k": k,
                            "predictor": name,
                            "selection": selection,
                            "region": region,
                            "tokens": n,
                            "region_tokens": int(rm.sum()),
                            "fraction_region": n / int(rm.sum()),
                            "squared_error_dense": float(error_dense[mask].mean()),
                            "L2_dense": float(np.sqrt(error_dense[mask]).mean()),
                            "squared_error_mean": float(error_mean[mask].mean()),
                            "L2_mean": float(np.sqrt(error_mean[mask]).mean()),
                            "gain_vs_direct": float(improvement.mean()),
                            "gain_CI_token_low": float(improvement.mean() - 1.96 * se),
                            "gain_CI_token_high": float(improvement.mean() + 1.96 * se),
                            "improved_fraction": float((improvement > 0).mean()),
                            "relative_error_reduction": float(improvement.mean() / max(data["L"][mask].mean(), 1e-15)),
                            "predictor_future_input": name == "oracle",
                            "selection_future_input": selection == "S_high_V_low",
                        }
                        rows.append(row)
                # All models share the same future-S analysis mask, never presented as deployable.
                zfinal = dense.copy()
                zfinal[quadrant] = z[quadrant]
                save_job(
                    scene,
                    f"quadrant_k{k}_{name}",
                    np.r_[condition, zfinal],
                    audio,
                    {
                        "classification": "dense oracle analysis",
                        "phase": "submission",
                        "selection": "S_high_V_low",
                        "k": k,
                        "predictor": name,
                        "selected_tokens": int(quadrant.sum()),
                        "selected_fraction": float(quadrant.mean()),
                        "oracle_upper_bound": name == "oracle",
                        "predictor_decision_inputs_only": name != "oracle",
                        "selection_analysis_only": True,
                    },
                )
            direct = np.square(drafts[k - 1] - dense).sum(1) / den
            meanerr = np.square(oracle - dense).sum(1) / den
            gain.append(
                {
                    "scene": scene,
                    "k": k,
                    "selected_tokens": int(quadrant.sum()),
                    "mean_gain": float((direct[quadrant] - meanerr[quadrant]).mean()),
                    "improved_fraction": float((direct[quadrant] > meanerr[quadrant]).mean()),
                }
            )
            print("PREDICTORS_DONE", scene, k, len(pred), flush=True)
    write(WORK / "predictor_errors.json", rows)
    csv_rows(WORK / "predictor_errors.csv", rows)
    write(WORK / "oracle_gain.json", gain)
    write(
        WORK / "input_audit.json",
        {
            "decision_inputs": [
                "current draft",
                "past drafts",
                "current same-step spatial and temporal drafts",
                "task-visible reference conditions",
            ],
            "forbidden_inputs_not_used": [
                "future branches",
                "dense final",
                "later denoising drafts",
            ],
            "oracle_exceptions": [
                "oracle predictor labels and upper bound",
                "R/B/V selection and S quadrant/replay selection",
            ],
            "temporal_visibility": "t+1 refers to spatial video time at the current denoising decision, jointly generated and already available; no later denoising draft is read",
            "reference_nn": "3x3 reference window minimizes current draft-to-reference squared L2, anchors nearest temporal first/last frame; no final matching",
            "residual": "k2/k3 mean of neighbors current-minus-previous draft; k1 unavailable",
            "sparse_map_weight": "not captured in saved source; skipped rather than replaced with dense attention attribution",
            "negative_controls": [
                "random same-frame non-neighbor mean",
                "within-video same-frame shuffled context (batch size1)",
                "wrong temporal offset one third duration",
                "shuffled reference",
                "residual random/shuffled/wrong-time",
            ],
        },
    )
    print("ANALYSIS_COMPLETE", len(rows), flush=True)


if __name__ == "__main__":
    main()
