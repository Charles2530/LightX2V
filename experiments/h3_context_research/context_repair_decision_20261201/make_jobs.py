"""Equal-mask commitment replay; all policy selectors are explicit oracles."""

import json
import shutil

import numpy as np
import torch
from common import ROOT, SCENES, WORK, csv_rows, write
from replay_core import replay


def job(scene, tag, z, audio, meta):
    p = WORK / "jobs" / scene / tag
    p.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "video": torch.from_numpy(z.astype(np.float32)),
            "audio": torch.from_numpy(audio),
        },
        p / "latents.pt",
    )
    write(p / "job.json", dict(scene=scene, tag=tag, **meta))
    return p


def main():
    rows = []
    curves = []
    choices = []
    scores = json.loads((WORK / "predictor_metrics.json").read_text())
    folds = json.loads((WORK / "splits.json").read_text())
    for scene in SCENES:
        f = WORK / "data" / scene
        drafts = np.load(f / "drafts_raw.npy")
        condition = np.load(f / "condition_rows.npy")
        audio = np.load(f / "dense_audio.npz")["audio"]
        initial = np.load(f / "initial_noise.npy")
        g = json.loads((f / "geometry.json").read_text())
        shape = (g["num_latent_frames"], 24, 42)
        steps = [dict(np.load(f / f"k{k}.npz")) for k in [1, 2, 3]]
        regions = dict(np.load(f / "regions.npz"))
        train = next(r["train"] for r in folds if r["test"] == [scene])
        # Best analytic selector uses only other scenes, fixed all-token mean error per decision.
        simple = []
        learned = []
        for k in [1, 2, 3]:
            candidates = sorted(
                {
                    r["method"]
                    for r in scores
                    if r["scene"] in train
                    and r["k"] == k
                    and r["group"] == "all"
                    and r["method"] not in ["direct", "oracle"]
                    and not r["method"].startswith("ridge_")
                    and not any(s in r["method"] for s in ["random", "shuffled", "wrong"])
                }
            )
            simple.append(
                min(
                    candidates,
                    key=lambda name: np.mean([r["error_to_mean"] for r in scores if r["scene"] in train and r["k"] == k and r["group"] == "all" and r["method"] == name]),
                )
            )
            # Fixed richest visual ridge, never select using test labels.
            learned.append("ridge_spatial_reference_temporal")
        choices.append(
            {
                "scene": scene,
                "analytic_selected_on": train,
                "analytic": simple,
                "learned": learned,
            }
        )
        job(
            scene,
            "dense",
            np.r_[condition, drafts[-1]],
            audio,
            {
                "classification": "dense oracle analysis",
                "phase": "baseline",
                "method": "dense",
            },
        )
        for seed in [1, 2]:
            original = ROOT / "experiments/h3_progressive/freeze_criteria_20261130/online" / scene / f"dense_seed{seed}/final_latents.pt"
            p = WORK / "jobs" / scene / f"dense_seed{seed}"
            p.mkdir(parents=True, exist_ok=True)
            shutil.copy2(original, p / "latents.pt")
            write(
                p / "job.json",
                {
                    "scene": scene,
                    "tag": f"dense_seed{seed}",
                    "phase": "sigma_reference",
                    "method": "dense",
                    "seed": seed,
                    "classification": "dense oracle analysis",
                    "archived_source": str(original),
                },
            )
        for k in [1, 2, 3]:
            mask = np.load(f / f"groups_k{k}.npz")["large_low"]
            np.savez_compressed(f / f"k{k}_candidate_masks.npz", large_low=mask)
            for method, predictor in [
                ("direct", "direct"),
                ("oracle", "oracle"),
                ("best_analytic", simple[k - 1]),
                ("ridge", learned[k - 1]),
            ]:
                pred = np.load(f / f"predictions_k{k}" / f"{predictor}.npy")
                z = drafts[-1].copy()
                z[mask] = pred[mask]
                job(
                    scene,
                    f"local_k{k}_{method}",
                    np.r_[condition, z],
                    audio,
                    {
                        "classification": "dense oracle analysis",
                        "phase": "submission",
                        "k": k,
                        "method": method,
                        "predictor": predictor,
                        "selection": "large_low",
                        "selected_tokens": int(mask.sum()),
                        "selected_fraction": float(mask.mean()),
                        "selection_analysis_only": True,
                    },
                )
        for budget in [0.2, 0.3, 0.4, 0.5]:
            for method in [
                "S_direct",
                "V_direct",
                "R_direct",
                "R_oracle",
                "R_analytic",
                "R_ridge",
                "three_oracle",
            ]:
                modified = []
                action_steps = []
                for k, d in enumerate(steps, 1):
                    dd = dict(d)
                    dd["S"] = d["S"] if method == "S_direct" else d["V"] if method == "V_direct" else d["R"]
                    pred = "oracle" if method in ["R_oracle", "three_oracle"] else simple[k - 1] if method == "R_analytic" else learned[k - 1] if method == "R_ridge" else "direct"
                    z = np.load(f / f"predictions_k{k}" / f"{pred}.npy")
                    actions = np.ones(len(z), np.int8) if pred == "direct" else np.full(len(z), 2, np.int8)
                    if method == "three_oracle":
                        # Oracle risk of current vs ridge-corrected, allowing Active by ranking minrisk.
                        risk = np.load(f / f"predictor_scores_k{k}.npz")
                        err = risk[learned[k - 1] + "__error_mean"]
                        direct = d["B"]
                        use_repair = err < direct
                        actions = np.where(use_repair, 2, 1).astype(np.int8)
                        z = drafts[k - 1].copy()
                        ridge = np.load(f / f"predictions_k{k}" / f"{learned[k - 1]}.npy")
                        z[use_repair] = ridge[use_repair]
                        dd["S"] = d["V"] + np.minimum(err, direct)
                    dd["mean"] = z
                    modified.append(dd)
                    action_steps.append(actions)
                z, frozen, when, curve, contexts, error = replay(scene, budget, "D_S_mean", drafts, modified, shape, initial)
                action = np.zeros(len(z), np.int8)
                for k in [1, 2, 3]:
                    action[when == k] = action_steps[k - 1][when == k]
                for row in curve:
                    row.update(method=method)
                curves.extend(curve)
                p = job(
                    scene,
                    f"replay_{int(budget * 100)}_{method}",
                    np.r_[condition, z],
                    audio,
                    {
                        "classification": "oracle replay",
                        "phase": "replay",
                        "method": method,
                        "target_budget": budget,
                        "actual_fraction": float(frozen.mean()),
                        "curve": curve,
                        "oracle_policy": True,
                        "speedup": None,
                        "policy": "S uses next draft; V/R and three-action risks branch oracle",
                        "oracle_repair_upper_bound": method == "R_oracle",
                    },
                )
                torch.save(
                    {
                        "frozen": torch.from_numpy(frozen),
                        "freeze_at": torch.from_numpy(when),
                        "action": torch.from_numpy(action),
                        "contexts": contexts,
                    },
                    p / "replay_state.pt",
                )
                for region, mask in regions.items():
                    delta = (z[mask] - drafts[-1][mask]).astype(float)
                    den = float(steps[0]["denominator"])
                    rows.append(
                        {
                            "classification": "oracle replay",
                            "scene": scene,
                            "method": method,
                            "budget": budget,
                            "actual_fraction": float(frozen.mean()),
                            "region": region,
                            "tokens": int(mask.sum()),
                            "latent_squared_error": float(error[mask].mean() / den),
                            "latent_L1": float(abs(delta).mean() / np.sqrt(den)),
                            "latent_L2": float(np.linalg.norm(delta, axis=1).mean() / np.sqrt(den)),
                            "direct": float((action[mask] == 1).mean()),
                            "repair": float((action[mask] == 2).mean()),
                            "active": float((action[mask] == 0).mean()),
                        }
                    )
            print("REPLAY_JOBS_DONE", scene, budget, flush=True)
    write(WORK / "replay_latent.json", rows)
    csv_rows(WORK / "replay_latent.csv", rows)
    write(WORK / "replay_curves.json", curves)
    csv_rows(WORK / "replay_curves.csv", curves)
    write(WORK / "predictor_choices.json", choices)
    print("JOBS_COMPLETE", len(list((WORK / "jobs").glob("*/*/job.json"))), flush=True)


if __name__ == "__main__":
    main()
