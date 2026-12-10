"""Decision-visible context predictors and negative controls; targets are never inputs."""

import numpy as np


def ring(grid, weighted=False):
    padded = np.pad(grid, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="reflect")
    result = np.zeros_like(grid, dtype=np.float64)
    total = 0.0
    _t, h, w, _c = grid.shape
    for dy in [-1, 0, 1]:
        for dx in [-1, 0, 1]:
            if dy == dx == 0:
                continue
            weight = 1 / np.sqrt(dx * dx + dy * dy) if weighted else 1.0
            result += weight * padded[:, 1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
            total += weight
    return result / total


def temporal(grid, mode):
    # All video-time tokens exist jointly at the same denoising decision, including t+1.
    if mode == "prev":
        return np.concatenate([grid[1:2], grid[:-1]], axis=0)
    if mode == "next":
        return np.concatenate([grid[1:], grid[-2:-1]], axis=0)
    if mode == "wrong":
        return np.roll(grid, max(2, len(grid) // 3), axis=0)
    return (temporal(grid, "prev") + temporal(grid, "next")) / 2


def random_ring(grid, rng):
    t, h, w, c = grid.shape
    flat = grid.reshape(t, h * w, c)
    position = np.arange(h * w)
    ids = rng.integers(0, h * w, (h * w, 8))
    yy, xx = np.divmod(position, w)
    iy, ix = np.divmod(ids, w)
    bad = (abs(iy - yy[:, None]) <= 1) & (abs(ix - xx[:, None]) <= 1)
    while bad.any():
        ids[bad] = rng.integers(0, h * w, int(bad.sum()))
        iy, ix = np.divmod(ids, w)
        bad = (abs(iy - yy[:, None]) <= 1) & (abs(ix - xx[:, None]) <= 1)
    return flat[:, ids].mean(2).reshape(grid.shape)


def reference(grid, condition, local_nn):
    t, h, w, c = grid.shape
    anchors = condition.reshape(-1, h, w, c).astype(np.float64)
    which = np.zeros(t, int) if len(anchors) == 1 else np.where(np.arange(t) < (t - 1) / 2, 0, len(anchors) - 1)
    fixed = anchors[which]
    if not local_nn:
        return fixed
    padded = np.pad(fixed, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="reflect")
    best = np.full(grid.shape[:-1], np.inf)
    out = np.empty_like(grid)
    for dy in [-1, 0, 1]:
        for dx in [-1, 0, 1]:
            candidate = padded[:, 1 + dy : 1 + dy + h, 1 + dx : 1 + dx + w]
            distance = np.square(grid - candidate).sum(-1)
            select = distance < best
            out[select] = candidate[select]
            best[select] = distance[select]
    return out


def generate(drafts, k, shape, condition, seed=7301):
    current = drafts[k - 1].astype(np.float64).reshape(*shape, 96)
    rng = np.random.default_rng(seed + k)
    spatial = ring(current)
    weighted = ring(current, True)
    permutation = rng.permutation(shape[1] * shape[2])
    result = {
        "direct": current,
        "spatial_mean": spatial,
        "spatial_distance": weighted,
        "temporal_prev": temporal(current, "prev"),
        "temporal_next": temporal(current, "next"),
        "temporal_mean": temporal(current, "mean"),
        "random_context": random_ring(current, rng),
        "shuffled_context": spatial.reshape(shape[0], -1, 96)[:, permutation].reshape(current.shape),
        "wrong_temporal": temporal(current, "wrong"),
    }
    if len(condition):
        fixed = reference(current, condition, False)
        result.update(
            reference_fixed=fixed,
            reference_local_nn=reference(current, condition, True),
            reference_shuffled=fixed.reshape(shape[0], -1, 96)[:, permutation].reshape(current.shape),
        )
    if k > 1:
        delta = current - drafts[k - 2].reshape(*shape, 96)
        result.update(
            residual_uniform=current + ring(delta),
            residual_distance=current + ring(delta, True),
            residual_temporal=current + temporal(delta, "mean"),
            residual_random=current + random_ring(delta, rng),
            residual_shuffled=current + ring(delta).reshape(shape[0], -1, 96)[:, permutation].reshape(current.shape),
            residual_wrong_temporal=current + temporal(delta, "wrong"),
        )
    return {name: np.ascontiguousarray(value.reshape(-1, 96), dtype=np.float32) for name, value in result.items()}
