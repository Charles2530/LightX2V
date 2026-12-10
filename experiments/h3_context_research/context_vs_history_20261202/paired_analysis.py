"""Paired temporal-block uncertainty, cross-half upper bound, fixed-mask replay inputs."""

import numpy as np
import torch
from common import SCENES, SOURCE, WORK, csv_rows, region_masks, write


def main():
    rows = []
    rng = np.random.default_rng(1012)
    for scene in SCENES:
        f = WORK / "data" / scene
        d = np.load(f / "drafts_raw.npy")
        n = len(d[0])
        shape = (n // 1008, 24, 42)
        native = torch.load(f / "native_masks.pt", weights_only=True)
        dense = torch.load(SOURCE / scene / "dense_drafts.pt", weights_only=True, map_location="cpu")
        cv = dense["geometry"]["num_condition_video_rows"]
        for k in [2, 3]:
            t = np.load(f / f"target_k{k}.npz")
            err = dict(np.load(f / f"errors_k{k}.npz"))
            remaining = native["remaining"][k].numpy()
            masks = region_masks(scene, shape)
            delta = ((d[k - 1] - d[k - 2]) ** 2).sum(1)
            delta[native["freeze_at"].numpy() < k] = 0
            masks["large_low"] = (delta >= np.quantile(delta, 0.75)) & (t["V"] <= np.quantile(t["V"], 0.25))
            for region, mask in masks.items():
                mask = mask & remaining
                ids = np.flatnonzero(mask)
                if not len(ids):
                    continue
                time = ids // 1008
                times = np.unique(time)
                for first, second in [("B", "A"), ("C", "B"), ("C", "A"), ("C_shuffle", "C")]:
                    a = err[second]
                    b = err[first]
                    framea = np.array([a[ids[time == tm]].sum(dtype=np.float64) for tm in times])
                    frameb = np.array([b[ids[time == tm]].sum(dtype=np.float64) for tm in times])
                    gains = []
                    for _ in range(1000):
                        pick = rng.integers(len(times), size=len(times))
                        gains.append(1 - frameb[pick].mean() / framea[pick].mean())
                    rows.append(
                        {
                            "scene": scene,
                            "k": k,
                            "region": region,
                            "tokens": len(ids),
                            "comparison": f"{first}_vs_{second}",
                            "gain": float(1 - b[mask].mean() / a[mask].mean()),
                            "gain_ci_low": float(np.quantile(gains, 0.025)),
                            "gain_ci_high": float(np.quantile(gains, 0.975)),
                            "resample": "latent-frame block; 1000; within-video conditional interval, not across prompt/seed generalization",
                            "oracle_crosshalf_gain": float(1 - err["oracle_crosshalf"][mask].mean() / err["A"][mask].mean()),
                        }
                    )
            # Same fixed locations, selected solely by causal current-minus-previous draft.
            ids = np.flatnonzero(remaining)
            count = min(len(ids), int(0.10 * n))
            order = ids[np.argsort(delta[ids], kind="stable")]
            selected = np.zeros(n, bool)
            selected[order[:count]] = True
            np.save(f / f"matched_mask_k{k}.npy", selected)
            vals = {"A": d[k - 1]}
            for m in ["B", "C", "C_shuffle"]:
                vals[m] = np.load(f / f"prediction_{m}_k{k}.npz")["value"]
            vals["oracle_half0"] = t["halves"][0]
            vals["oracle_half1"] = t["halves"][1]
            for method, value in vals.items():
                p = WORK / "jobs" / scene / f"replay_k{k}_{method}"
                p.mkdir(parents=True, exist_ok=True)
                video = dense["snapshots"][3]["video"].clone()
                video[cv:][selected] = torch.from_numpy(value[selected])
                torch.save({"video": video, "audio": dense["snapshots"][3]["audio"]}, p / "latents.pt")
                torch.save({"frozen": torch.from_numpy(selected)}, p / "replay_state.pt")
                write(
                    p / "job.json",
                    {
                        "scene": scene,
                        "method": method,
                        "phase": "replay",
                        "classification": "oracle replay",
                        "k": k,
                        "fraction": float(selected.mean()),
                        "mask_source": "lowest causal adjacent difference among all tokens native freeze still computes after this forward; equal 10% full-video mask for all predictors",
                        "audio": "dense final",
                        "future_active_trajectory": "unchanged dense final on all nonselected tokens",
                        "oracle_repair": method.startswith("oracle"),
                    },
                )
    csv_rows(WORK / "paired_comparison.csv", rows)


if __name__ == "__main__":
    main()
