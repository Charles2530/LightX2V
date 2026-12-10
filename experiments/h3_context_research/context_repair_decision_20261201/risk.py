"""Population branch risk and fixed d23 groups; oracle labels never feed predictors."""

import numpy as np
import torch
from common import SCENES, SOURCE, WORK, csv_rows, write


def groups(d23, v, regions):
    large = (d23 >= np.quantile(d23, 0.75)) & (v < np.quantile(v, 0.25))
    small = (d23 < np.quantile(d23, 0.25)) & (v >= np.quantile(v, 0.75))
    return {
        **regions,
        "large_low": large,
        "small_high": small,
        **{f"{name}&large_low": mask & large for name, mask in regions.items() if name != "all"},
        **{f"{name}&small_high": mask & small for name, mask in regions.items() if name != "all"},
    }


def main():
    rows = []
    checks = []
    for scene in SCENES:
        f = WORK / "data" / scene
        drafts = np.load(f / "drafts_raw.npy").astype(float)
        regions = dict(np.load(f / "regions.npz"))
        n = len(drafts[0])
        d23 = np.square(drafts[2] - drafts[1]).sum(1)
        for k in [1, 2, 3]:
            d = dict(np.load(f / f"k{k}.npz"))
            den = float(d["denominator"])
            current = drafts[k - 1]
            mean = d["mean"].astype(float)
            # Recover the exact FP64 mean from original branches, not the stored FP32 export.
            cv = len(np.load(f / "condition_rows.npy"))
            y = np.stack(
                [
                    torch.load(
                        SOURCE / scene / f"full_k{k}_b{b}.pt",
                        map_location="cpu",
                        weights_only=True,
                    )["video"][cv:]
                    .double()
                    .numpy()
                    for b in range(8)
                ]
            )
            mean = y.mean(0)
            v = np.square(y - mean).sum(2).mean(0)
            bias = np.square(mean - current).sum(1)
            risk = np.square(y - current).sum(2).mean(0)
            error = risk - v - bias
            relative = abs(error) / np.maximum(risk, 1e-15)
            assert relative.max() < 1e-12
            masks = groups(d23, v, regions)
            np.savez_compressed(f / f"groups_k{k}.npz", **masks)
            diff = mean - current
            branchdiff = y - current
            cosine = 1 - (current * mean).sum(1) / np.maximum(np.linalg.norm(current, axis=1) * np.linalg.norm(mean, axis=1), 1e-15)
            scalars = {
                "d23": d23 / den,
                "S_step": d["S"],
                "V": v / den,
                "V_sampleddof1": v * 8 / 7 / den,
                "B": bias / den,
                "R_direct": risk / den,
                "latent_L1_mean": abs(diff).mean(1) / np.sqrt(den),
                "latent_L2_mean": np.linalg.norm(diff, axis=1) / np.sqrt(den),
                "cosine_to_mean": cosine,
                "draft_branch_L1": abs(branchdiff).mean((0, 2)) / np.sqrt(den),
                "draft_branch_L2": np.linalg.norm(branchdiff, axis=2).mean(0) / np.sqrt(den),
                "mean_branch_L2": np.linalg.norm(y - mean, axis=2).mean(0) / np.sqrt(den),
                "L_dense": d["L"],
            }
            np.savez_compressed(
                f / f"risk_k{k}.npz",
                **scalars,
                mu=mean.astype(np.float32),
                delta=diff.astype(np.float32),
                denominator=den,
                **{
                    key + "_raw": value
                    * (
                        den
                        if key
                        in [
                            "d23",
                            "S_step",
                            "V",
                            "V_sampleddof1",
                            "B",
                            "R_direct",
                            "L_dense",
                        ]
                        else np.sqrt(den)
                        if "L1" in key or "L2" in key
                        else 1.0
                    )
                    for key, value in scalars.items()
                },
            )
            for group, mask in masks.items():
                count = int(mask.sum())
                row = {
                    "classification": "dense oracle analysis",
                    "scene": scene,
                    "k": k,
                    "group": group,
                    "tokens": count,
                    "fraction_all": count / n,
                    "decision_uses_fixed_d23": True,
                }
                for key, value in scalars.items():
                    row[key] = float(value[mask].mean()) if count else None
                rows.append(row)
            checks.append(
                {
                    "scene": scene,
                    "k": k,
                    "identity_max_abs": float(abs(error).max()),
                    "identity_mean_abs": float(abs(error).mean()),
                    "identity_max_relative": float(relative.max()),
                    "identity_mean_relative": float(relative.mean()),
                    "variance": "population trace ddof0; sampleddof1 diagnostic exported",
                }
            )
            print(
                "RISK_DONE",
                scene,
                k,
                "large_low",
                int(masks["large_low"].sum()),
                "fraction",
                float(masks["large_low"].mean()),
                flush=True,
            )
    write(WORK / "risk_metrics.json", rows)
    csv_rows(WORK / "risk_metrics.csv", rows)
    write(WORK / "risk_by_region.json", [r for r in rows if r["group"] != "all"])
    csv_rows(WORK / "risk_by_region.csv", [r for r in rows if r["group"] != "all"])
    write(WORK / "identity_checks.json", checks)
    print("RISK_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
