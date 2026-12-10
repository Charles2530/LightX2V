"""Extend validated branch targets without changing source files."""

import shutil

import numpy as np
from common import SCENES, WORK, csv_rows, write

PRIOR = WORK.parent / "context_confirmation_20261201"


def main():
    rows = []
    for scene in SCENES:
        for k in [1, 2, 3]:
            path = WORK / "data" / scene / f"k{k}.npz"
            d = dict(np.load(path))
            error = d["R_raw"] - d["V_raw"] - d["B_raw"]
            row = {
                "scene": scene,
                "k": k,
                "max_abs_raw": float(abs(error).max()),
                "mean_abs_raw": float(abs(error).mean()),
                "max_relative": float((abs(error) / np.maximum(abs(d["R_raw"]), 1e-15)).max()),
                "mean_relative": float((abs(error) / np.maximum(abs(d["R_raw"]), 1e-15)).mean()),
                "max_abs_normalized": float(abs(error).max() / d["denominator"]),
            }
            rows.append(row)
            for key in ["V", "B", "R", "L", "S"]:
                d[key + "_log1p"] = np.log1p(d[key])
                d[key + "_raw_log1p"] = np.log1p(d[key + "_raw"])
            np.savez_compressed(path, **d)
    csv_rows(WORK / "identity_checks.csv", rows)
    write(WORK / "identity_checks.json", rows)
    shutil.copy2(PRIOR / "statistics/metrics.csv", WORK / "risk_metrics.csv")
    shutil.copy2(PRIOR / "statistics/metrics.json", WORK / "risk_metrics.json")
    shutil.copy2(PRIOR / "statistics/quadrants.csv", WORK / "quadrant_statistics.csv")
    shutil.copy2(PRIOR / "statistics/quadrants.json", WORK / "quadrant_statistics.json")
    shutil.copy2(PRIOR / "seed_sigma.json", WORK / "seed_sigma.json")
    write(
        WORK / "oracle_targets.json",
        {
            "format": "per-scene per-step compressed npz under data/<scene>/k<k>.npz",
            "keys": [
                "mean",
                "V",
                "B",
                "R",
                "L",
                "S",
                "*_raw",
                "*_log1p",
                "*_raw_log1p",
            ],
            "branch_count": 8,
            "total_branches": 72,
            "identity": rows,
            "risk_metrics": "reused numerically identical prior analysis;1000 paired token bootstrap; per-scene per-k globalL75 labels",
            "source_metrics": str(PRIOR / "statistics"),
            "k_to_snapshot": "k1/2/3 = snapshots0/1/2; S3=L3 and S contains future draft",
        },
    )
    print("SETUP_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
