import csv
import json
import os
from pathlib import Path

import numpy as np

root = Path(os.environ["R"])
data = {}
for folder in [Path(os.environ["PR"]), Path(os.environ["PURE"])]:
    for r in csv.DictReader((folder / "samples.csv").open()):
        if r["cohort"] == "main":
            data[int(r["steps"]), int(r["seed"]), r["method"]] = [float(r["video_mse"]), float(r["audio_mse"])]
for f in root.glob("run?.jsonl"):
    for r in map(json.loads, f.open()):
        data[r["steps"], r["seed"], r["method"]] = r["mse"]
for seed in range(722001, 722017):
    if (14, seed, "Last") in data:
        data[14, seed, "PhysLast"] = data[14, seed, "Last"]
idx = np.random.default_rng(722001).integers(16, size=(20000, 16))
for n in (4, 6, 8, 10, 12, 14):
    methods = ["A", "A2", "Last", "PhysLast", "W", "CAB"]
    seeds = [s for s in range(722001, 722017) if all((n, s, m) in data for m in methods)]
    if len(seeds) != 16:
        continue
    print("N", n)

    def x(m):
        z = np.array([data[n, s, m] for s in seeds])
        return np.column_stack((np.sqrt(z.prod(1)), z))

    for m in methods:
        print(m, np.exp(np.log(x(m)).mean(0)).round(7))
    for b in ("A2", "PhysLast", "W", "CAB"):
        logs = np.log(x("Last") / x(b))
        lo, hi = 100 * np.expm1(np.quantile(logs[idx].mean(1), [0.025, 0.975], axis=0))
        print("Last vs", b, 100 * np.expm1(logs.mean(0)), lo, hi, "wins", (logs < 0).sum(0))
