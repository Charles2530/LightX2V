"""Intersect candidate sets with fixed semantic boxes; no new model computations."""

import numpy as np
from common import SCENES, WORK, csv_rows, write


def main():
    import json

    rows = json.loads((WORK / "submissions_latent.json").read_text())
    for scene in SCENES:
        folder = WORK / "data" / scene
        drafts = np.load(folder / "drafts_raw.npy").astype(float)
        regions = dict(np.load(folder / "regions.npz"))
        final = drafts[-1]
        for k in [1, 2, 3]:
            d = np.load(folder / f"k{k}.npz")
            pred = dict(np.load(folder / f"k{k}_predictors.npz"))
            candidates = dict(np.load(folder / f"k{k}_candidate_masks.npz"))
            den = float(d["denominator"])
            for selection, cmask in candidates.items():
                for region, rmask in regions.items():
                    if region == "all":
                        continue
                    mask = cmask & rmask
                    n = int(mask.sum())
                    for name, z in pred.items():
                        z = z.astype(float)
                        e = np.square(z - final).sum(1)
                        ey = np.square(z - d["mean"]).sum(1)
                        rows.append(
                            {
                                "classification": "dense oracle analysis",
                                "scene": scene,
                                "k": k,
                                "region_or_selection": selection + "&" + region,
                                "predictor": name,
                                "tokens": n,
                                "fraction_of_fixed_region": n / int(rmask.sum()),
                                "oracle_upper_bound": name == "oracle_mean",
                                "decision_inputs_only": name != "oracle_mean",
                                "latent_squared_error_dense": float(e[mask].mean() / den) if n else None,
                                "latent_L2_dense": float(np.sqrt(e[mask] / den).mean()) if n else None,
                                "latent_squared_error_branch_mean": float(ey[mask].mean() / den) if n else None,
                                "latent_L2_branch_mean": float(np.sqrt(ey[mask] / den).mean()) if n else None,
                                "better_than_current_fraction": float((e[mask] < d["L_raw"][mask]).mean()) if n else None,
                            }
                        )
    write(WORK / "submissions_latent_regions.json", rows)
    csv_rows(WORK / "submissions_latent_regions.csv", rows)
    # Required wide submission-error table; square error and L2 units remain separate.
    grouped = {}
    for r in rows:
        key = (r["scene"], r["k"], r["region_or_selection"])
        out = grouped.setdefault(key, {"scene": key[0], "k": key[1], "region": key[2], "tokens": r["tokens"]})
        out[r["predictor"] + "_normalized_squared_error"] = r["latent_squared_error_dense"]
        out[r["predictor"] + "_normalized_L2"] = r["latent_L2_dense"]
    csv_rows(WORK / "submission_error_table.csv", list(grouped.values()))
    write(WORK / "submission_error_table.json", list(grouped.values()))


if __name__ == "__main__":
    main()
