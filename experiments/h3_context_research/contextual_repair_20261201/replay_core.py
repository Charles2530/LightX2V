"""Fixed-dense replay with native bucket and Support rules."""

import math

import numpy as np
from scipy.ndimage import gaussian_filter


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
        ids = np.flatnonzero(active & d.get("_eligible", np.ones(n, bool)))
        assert len(ids) >= cumulative[k - 1] - int(frozen.sum())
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
