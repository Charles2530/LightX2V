"""Current-information predictors, oracle mean submissions and fixed-dense replay."""

import math

import numpy as np
import torch
from common import SCENES, WORK, csv_rows, quadrants, write
from scipy.ndimage import gaussian_filter, uniform_filter


def predictors(scene, k, drafts, mean, condition, shape):
    current = drafts[k - 1].astype(np.float64)
    grid = current.reshape(*shape, 96)
    # Eight neighbours; current centre excluded. Mirror padding follows torch reflect.
    neighbor = (uniform_filter(grid, size=(1, 3, 3, 1), mode="mirror") * 9 - grid) / 8
    temporal = np.empty_like(grid)
    temporal[1:-1] = (grid[:-2] + grid[2:]) / 2
    temporal[0] = grid[1]
    temporal[-1] = grid[-2]
    result = {
        "draft": current,
        "oracle_mean": mean.astype(np.float64),
        "neighbors": neighbor.reshape(-1, 96),
        "temporal": temporal.reshape(-1, 96),
    }
    plane = shape[1] * shape[2]
    if len(condition):
        anchors = condition.reshape(-1, shape[1], shape[2], 96).astype(np.float64)
        selector = np.zeros(shape[0], dtype=int) if len(anchors) == 1 else np.where(np.arange(shape[0]) < (shape[0] - 1) / 2, 0, len(anchors) - 1)
        result["reference"] = anchors[selector].reshape(-1, 96)
        assert len(result["reference"]) == shape[0] * plane
    return result


def select_mask(score, fraction):
    mask = np.zeros(len(score), bool)
    mask[np.argsort(score, kind="stable")[: int(len(score) * fraction)]] = True
    return mask


def save_job(scene, tag, rows, audio, metadata):
    folder = WORK / "jobs" / scene / tag
    folder.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "video": torch.from_numpy(rows.astype(np.float32)),
            "audio": torch.from_numpy(audio),
        },
        folder / "latents.pt",
    )
    write(folder / "job.json", dict(scene=scene, tag=tag, **metadata))


def smooth(values, active, shape):
    mask = active.reshape(shape).astype(np.float64)
    return (gaussian_filter(values.reshape(shape) * mask, sigma=1.0, radius=4, mode="mirror") / np.maximum(gaussian_filter(mask, sigma=1.0, radius=4, mode="mirror"), 1e-12)).reshape(-1)


def replay(scene, budget, method, drafts, steps, shape, initial):
    n = len(initial)
    frozen = np.zeros(n, bool)
    committed = drafts[-1].astype(np.float64).copy()
    freeze_at = np.zeros(n, np.int8)
    lattice = np.broadcast_to(
        (np.arange(shape[1])[:, None] % 2 == 0) & (np.arange(shape[2])[None, :] % 2 == 0),
        shape,
    ).reshape(-1)
    bucket = 1024
    target = n - min(math.ceil((n - int(budget * n)) / bucket) * bucket, n)
    # Three marginal decisions, common cumulative counts under the native bucket rule.
    p = 1 - (1 - budget) ** (1 / 3)
    cumulative = []
    previous = 0
    for k in [1, 2, 3]:
        desired = target if k == 3 else int(n * (1 - (1 - p) ** k))
        active = n - previous
        take = min(max(desired - previous, 0), target - previous)
        take = active - min(math.ceil((active - take) / bucket) * bucket, active)
        previous += take
        cumulative.append(previous)
    curve = []
    check = []
    for k in [1, 2, 3]:
        d = steps[k - 1]
        score = d["S"] if method in ["A_S", "D_S_mean"] else d["V"] if method == "B_V" else d["R"]
        active = ~frozen
        scores = smooth(score, active, shape)
        ids = np.flatnonzero(active)
        chosen = ids[np.argsort(scores[ids], kind="stable")[: cumulative[k - 1] - int(frozen.sum())]]
        submission = d["mean"] if method in ["D_S_mean", "E_R_mean"] else drafts[k - 1]
        committed[chosen] = submission[chosen]
        frozen[chosen] = True
        freeze_at[chosen] = k
        context = frozen & lattice
        context_ids = np.flatnonzero(context)
        remainder = len(context_ids) % bucket
        # Native nearest bucket context: drop/spread or add evenly spaced off-grid rows.
        if remainder:
            extra = np.flatnonzero(frozen & ~context)
            grow = bucket - remainder
            if 2 * remainder >= bucket and grow <= len(extra):
                context_ids = np.sort(np.r_[context_ids, extra[np.arange(grow) * len(extra) // grow]])
            else:
                count = len(context_ids) - remainder
                context_ids = context_ids[np.arange(count) * len(context_ids) // count] if count else context_ids[:0]
        sigma = np.array([1.0, 0.9473684430122375, 0.8571428656578064, 0.6666666865348816])[k]
        context_rows = (1 - sigma) * committed[context_ids] + sigma * initial[context_ids]
        check.append(
            {
                "k": k,
                "sigma_next": float(sigma),
                "context_ids": context_ids,
                "context_rows": context_rows.astype(np.float32),
            }
        )
        curve.append(
            {
                "scene": scene,
                "method": method,
                "budget": budget,
                "decision_forward": k,
                "frozen_count": int(frozen.sum()),
                "frozen_ratio": float(frozen.mean()),
                "new_tokens": len(chosen),
                "context_rows": len(context_ids),
                "active_rows_next": int((~frozen).sum()),
                "active_dense_unchanged": True,
            }
        )
    error = ((committed - drafts[-1]) ** 2).sum(1)
    assert np.array_equal(committed[~frozen], drafts[-1][~frozen])
    return committed, frozen, freeze_at, curve, check, error


def main():
    torch.set_num_threads(8)
    rows = []
    curves = []
    replay_rows = []
    for scene in SCENES:
        folder = WORK / "data" / scene
        geom = __import__("json").loads((folder / "geometry.json").read_text())
        shape = (
            geom["num_latent_frames"],
            geom["latent_height"] // 2,
            geom["latent_width"] // 2,
        )
        condition = np.load(folder / "condition_rows.npy")
        drafts = np.load(folder / "drafts_raw.npy")
        final = drafts[-1].astype(float)
        audio = np.load(folder / "dense_audio.npz")["audio"]
        masks = dict(np.load(folder / "regions.npz"))
        steps = [dict(np.load(folder / f"k{k}.npz")) for k in [1, 2, 3]]
        den = float(steps[0]["denominator"])
        initial = np.load(folder / "initial_noise.npy")
        save_job(
            scene,
            "dense",
            np.concatenate([condition, final]),
            audio,
            {
                "classification": "dense oracle analysis",
                "phase": "baseline",
                "method": "dense",
                "k": 4,
                "region_mask": "all",
            },
        )
        for k, d in enumerate(steps, 1):
            pred = predictors(scene, k, drafts, d["mean"], condition, shape)
            # Save 24-channel variance by summing its four patch coordinates, as well as96-coordinate variance.
            channel = d["V_channel_raw"].reshape(len(final), 24, 4).sum(2)
            np.savez_compressed(
                folder / f"k{k}_physical_channel_variance.npz",
                raw=channel,
                normalized=channel / den,
            )
            candidates = {
                "S_low30": select_mask(d["S"], 0.30),
                "R_low30": select_mask(d["R"], 0.30),
                "S_high_V_low": quadrants(d["S"], d["V"], True)["S_high_V_low"],
            }
            summaries = {
                "all": masks["all"],
                **{name: mask for name, mask in masks.items() if name != "all"},
                **candidates,
            }
            np.savez_compressed(folder / f"k{k}_candidate_masks.npz", **candidates)
            np.savez_compressed(
                folder / f"k{k}_predictors.npz",
                **{name: val.astype(np.float32) for name, val in pred.items()},
            )
            for selection, mask in summaries.items():
                for name, z in pred.items():
                    n = int(mask.sum())
                    e = np.square(z - final).sum(1)
                    ey = np.square(z - d["mean"]).sum(1)
                    row = {
                        "classification": "dense oracle analysis",
                        "scene": scene,
                        "k": k,
                        "region_or_selection": selection,
                        "predictor": name,
                        "tokens": n,
                        "oracle_upper_bound": name == "oracle_mean",
                        "decision_inputs_only": name not in ["oracle_mean"],
                        "latent_squared_error_dense": float(e[mask].mean() / den) if n else None,
                        "latent_L2_dense": float(np.sqrt(e[mask] / den).mean()) if n else None,
                        "latent_squared_error_branch_mean": float(ey[mask].mean() / den) if n else None,
                        "latent_L2_branch_mean": float(np.sqrt(ey[mask] / den).mean()) if n else None,
                        "better_than_current_fraction": float((e[mask] < d["L_raw"][mask]).mean()) if n else None,
                    }
                    rows.append(row)
            for selection, mask in candidates.items():
                for name, z in pred.items():
                    video = final.copy()
                    video[mask] = z[mask]
                    tag = f"commit_k{k}_{selection}_{name}"
                    save_job(
                        scene,
                        tag,
                        np.concatenate([condition, video]),
                        audio,
                        {
                            "classification": "dense oracle analysis",
                            "phase": "submission",
                            "k": k,
                            "selection": selection,
                            "predictor": name,
                            "oracle_upper_bound": name == "oracle_mean",
                            "selection_analysis_only": True,
                            "predictor_decision_inputs_only": name != "oracle_mean",
                            "selected_tokens": int(mask.sum()),
                            "selected_fraction": float(mask.mean()),
                            "audio": "dense final unchanged",
                        },
                    )
            # Per-region upper-bound comparison including the required sign quadrant.
            print(
                "SUBMISSION_PREPARED",
                scene,
                k,
                "candidate sets",
                [(n, int(m.sum())) for n, m in candidates.items()],
                flush=True,
            )
        for budget in [0.3, 0.5]:
            for method in ["A_S", "B_V", "C_R", "D_S_mean", "E_R_mean"]:
                z, frozen, freeze_at, curve, contexts, error = replay(scene, budget, method, drafts, steps, shape, initial)
                curves += curve
                tag = f"replay_{int(budget * 100)}_{method}"
                save_job(
                    scene,
                    tag,
                    np.concatenate([condition, z]),
                    audio,
                    {
                        "classification": "oracle replay",
                        "phase": "replay",
                        "method": method,
                        "target_budget": budget,
                        "actual_fraction": float(frozen.mean()),
                        "oracle_repair_upper_bound": method in ["D_S_mean", "E_R_mean"],
                        "selection_scores": "S forward-looking; V/R branch-oracle; all analysis-only",
                        "support": "native stride2 spatial lattice, nearest1024 bucket, current sigma, original initial noise; active dense unchanged; no forward evaluations",
                        "curve": curve,
                        "audio": "dense final unchanged",
                    },
                )
                torch.save(
                    {
                        "frozen": torch.from_numpy(frozen),
                        "freeze_at": torch.from_numpy(freeze_at),
                        "contexts": contexts,
                    },
                    WORK / "jobs" / scene / tag / "replay_state.pt",
                )
                for region, mask in masks.items():
                    replay_rows.append(
                        {
                            "classification": "oracle replay",
                            "scene": scene,
                            "method": method,
                            "budget": budget,
                            "actual_fraction": float(frozen.mean()),
                            "region": region,
                            "tokens": int(mask.sum()),
                            "latent_squared_error_dense": float(error[mask].mean() / den),
                            "latent_L2_dense": float(np.sqrt(error[mask] / den).mean()),
                        }
                    )
    write(WORK / "submissions_latent.json", rows)
    csv_rows(WORK / "submissions_latent.csv", rows)
    write(WORK / "replay_latent.json", replay_rows)
    csv_rows(WORK / "replay_latent.csv", replay_rows)
    write(WORK / "replay_curves.json", curves)
    csv_rows(WORK / "replay_curves.csv", curves)
    jobs = list((WORK / "jobs").glob("*/*/job.json"))
    print("JOBS_READY", len(jobs), flush=True)


if __name__ == "__main__":
    main()
