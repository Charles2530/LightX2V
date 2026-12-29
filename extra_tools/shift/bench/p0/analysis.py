"""Paired leave-one-out diagnostics and the multimodal error-band breakdown."""

import numpy as np
from data import budgets, read, root, save

rows = read(root / "samples.csv")
effects = read(root / "effects.csv")
result = []
for n in budgets:

    def group(m, k):
        z = sorted([r for r in rows if int(r["steps"]) == n and r["method"] == m], key=lambda r: r["seed"])
        assert len(z) == 16
        return np.array([float(r[k]) for r in z])

    for baseline in ("A2", "PhysLast", "W", "CAB"):
        for metric in ("G", "video_mse", "audio_mse", "video_low", "video_high"):
            d = np.log(group("Last", metric) / group(baseline, metric))
            change = 100 * np.expm1((d.sum() - d) / 15)
            result.append(dict(steps=n, vs=baseline, metric=metric, min_change=change.min(), max_change=change.max(), omit_min=722001 + int(change.argmin()), omit_max=722001 + int(change.argmax())))
save("leave_one_out.csv", result)
# Keep error-band effects together with their sample pairing and intervals.
save("residual_effects.csv", [r for r in effects if r["method"] == "Last" and r["vs"] == "W"])
focused = []
for row in rows:
    n = int(row["steps"])
    if n not in budgets:
        continue
    ref = next(r for r in rows if r["seed"] == row["seed"] and r["steps"] == "200")
    baseline = next(r for r in rows if r["seed"] == row["seed"] and int(r["steps"]) == n and r["method"] == "A2")
    cap = next(r for r in rows if r["seed"] == row["seed"] and int(r["steps"]) == n and r["method"] == "Last")
    focused.append(
        dict(
            steps=n,
            method=row["method"],
            seed=row["seed"],
            name=row["name"],
            G=row["G"],
            pct_vs_A2=100 * (float(row["G"]) / float(baseline["G"]) - 1),
            pct_vs_Last=100 * (float(row["G"]) / float(cap["G"]) - 1),
            sharp_ratio=float(row["edge"]) / float(ref["edge"]),
            mp4=row["mp4"],
        )
    )
save("sample_effects.csv", focused)
for n in (6, 8):
    print("Largest sharpness ratios", n)
    for r in sorted([r for r in focused if r["steps"] == n and r["method"] in ("A2", "W", "CAB")], key=lambda r: r["sharp_ratio"], reverse=True)[:8]:
        print(r)
