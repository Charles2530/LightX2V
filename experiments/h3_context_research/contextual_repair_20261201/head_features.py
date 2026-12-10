"""Features from decision-visible drafts and observational hidden projections only."""

import json

import numpy as np
from common import WORK
from predictors import reference, ring, temporal


def features(scene, k, version, control=None, drafts=None):
    folder = WORK / "data" / scene
    geom = json.loads((folder / "geometry.json").read_text())
    shape = (geom["num_latent_frames"], 24, 42)
    if drafts is None:
        drafts = np.load(folder / "drafts_raw.npy", mmap_mode="r")
    current = drafts[k - 1].astype(np.float32)
    delta = np.zeros_like(current) if k == 1 else current - drafts[k - 2]
    h = np.load(WORK / "features" / scene / f"k{k}_hidden64.npy")
    sigma = [1.0, 0.9473684430122375, 0.8571428656578064][k - 1]
    base = np.concatenate(
        [
            h,
            current,
            delta,
            np.full((len(h), 1), sigma, np.float32),
            np.full((len(h), 1), k > 1, np.float32),
        ],
        axis=1,
    )
    if version == 1:
        return base
    grid = h.reshape(*shape, 64)
    maximum = np.full_like(grid, -np.inf)
    padded = np.pad(grid, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="reflect")
    for dy in [-1, 0, 1]:
        for dx in [-1, 0, 1]:
            if dx == dy == 0:
                continue
            maximum = np.maximum(maximum, padded[:, 1 + dy : 1 + dy + 24, 1 + dx : 1 + dx + 42])
    blocks = [
        ring(grid).reshape(-1, 64),
        maximum.reshape(-1, 64),
        ring(grid, True).reshape(-1, 64),
        temporal(grid, "mean").reshape(-1, 64),
    ]
    condition = np.load(folder / "condition_rows.npy")
    reference_value = reference(current.reshape(*shape, 96), condition, False).reshape(-1, 96) if len(condition) else np.zeros_like(current)
    spatial_draft = ring(current.reshape(*shape, 96)).reshape(-1, 96)
    blocks.extend(
        [
            reference_value,
            current - spatial_draft,
            np.full((len(h), 1), bool(len(condition)), np.float32),
        ]
    )
    if control in ["shuffled", "random"]:
        rng = np.random.default_rng(5721 + k)
        for index, block in enumerate(blocks[:-1]):
            ids = rng.permutation(24 * 42) if control == "shuffled" else rng.integers(0, 24 * 42, 24 * 42)
            blocks[index] = block.reshape(shape[0], 24 * 42, -1)[:, ids].reshape(block.shape)
    elif control == "wrongtime":
        blocks[3] = temporal(grid, "wrong").reshape(-1, 64)
    return np.concatenate([base, *blocks], axis=1).astype(np.float32)
