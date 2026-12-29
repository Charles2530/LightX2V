"""Evaluate the predefined video bands before VAE scoring finishes."""

import numpy as np
from data import budgets, metadata, save
from eval_pairs import bands, load

meta = metadata()
rows = []
for seed in range(722001, 722017):
    truth = load(*meta[seed, 200, "Ref"])[0]
    for n in budgets:
        for m in ("Last", "W"):
            x = load(*meta[seed, n, m])[0]
            low, high = bands(x.double() - truth.double())
            rows.append(dict(seed=seed, steps=n, method=m, low=low, high=high))
save("band_pairs.csv", rows)
idx = np.random.default_rng(722001).integers(16, size=(20000, 16))
stats = []
for n in budgets:
    for metric in ("low", "high"):

        def a(m):
            return np.array([r[metric] for r in rows if r["steps"] == n and r["method"] == m])

        d = np.log(a("Last") / a("W"))
        lo, hi = 100 * np.expm1(np.quantile(d[idx].mean(1), [0.025, 0.975]))
        stats.append(dict(steps=n, band=metric, change=100 * np.expm1(d.mean()), lo=lo, hi=hi, wins=int(sum(d < 0))))
        print(n, metric, *[round(float(v), 4) for v in list(stats[-1].values())[2:]])
save("band_effects.csv", stats)
