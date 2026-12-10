"""Matched-frame quality changes, temporal-block descriptive intervals and exact masks."""

import numpy as np
from common import SCENES, WORK, csv_rows

rng = np.random.default_rng(120212)
rows = []
for scene in SCENES:
    for prefix in ["online_fixed", "replay_k2", "replay_k3"]:
        paths = {m: WORK / "jobs" / scene / (m + "_matched" if prefix == "online_fixed" else prefix + "_" + m) for m in ["A", "B", "C"]}
        for first, second in [("B", "A"), ("C", "A"), ("C", "B")]:
            a = np.load(paths[second] / "quality_arrays.npz")
            b = np.load(paths[first] / "quality_arrays.npz")
            for metric in ["musiq_full", "musiq_local", "laplacian_full", "laplacian_local", "pixel_L1_full", "pixel_L1_local", "pixel_L2_local"]:
                av = a[metric]
                bv = b[metric]
                assert len(av) == len(bv)
                length = 4 if metric.startswith("musiq") else 16
                blocks = [(bv[i : i + length] - av[i : i + length]).sum(dtype=np.float64) for i in range(0, len(av), length)]
                counts = np.array([min(length, len(av) - i) for i in range(0, len(av), length)])
                blocks = np.array(blocks)
                pick = rng.integers(len(blocks), size=(1000, len(blocks)))
                ci = blocks[pick].sum(1) / counts[pick].sum(1)
                rows.append(
                    {
                        "scene": scene,
                        "comparison_set": prefix,
                        "comparison": first + "_vs_" + second,
                        "metric": metric,
                        "first_mean": float(bv.mean()),
                        "second_mean": float(av.mean()),
                        "difference": float((bv - av).mean()),
                        "difference_ci_low": float(np.quantile(ci, 0.025)),
                        "difference_ci_high": float(np.quantile(ci, 0.975)),
                        "relative_change": float((bv.mean() - av.mean()) / max(abs(av.mean()), 1e-20)),
                        "samples": len(av),
                        "block_length": length,
                        "ci_note": "within-one-video descriptive temporal-block interval; not seed or prompt population CI",
                        "classification": "controlled real inference" if prefix == "online_fixed" else "oracle replay",
                    }
                )
csv_rows(WORK / "quality_comparisons.csv", rows)
print("QUALITY_COMPARISONS", len(rows), flush=True)
