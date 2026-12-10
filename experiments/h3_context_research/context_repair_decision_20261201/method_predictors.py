"""Current-information analytic and leave-one-scene-out linear residual predictors."""

import json

import cv2
import numpy as np
from common import WORK
from predictors import generate, reference, ring, temporal

PRIOR = WORK.parent / "contextual_repair_20261201"


def analytic(drafts, k, shape, condition):
    pred = generate(drafts, k, shape, condition)
    current = drafts[k - 1].reshape(*shape, 96).astype(float)
    padded = np.pad(current, ((0, 0), (1, 1), (1, 1), (0, 0)), mode="reflect")
    best = np.full(shape, np.inf)
    nearest = np.empty_like(current)
    cardinal = []
    for dy in [-1, 0, 1]:
        for dx in [-1, 0, 1]:
            if dx == dy == 0:
                continue
            candidate = padded[:, 1 + dy : 1 + dy + shape[1], 1 + dx : 1 + dx + shape[2]]
            dist = np.square(candidate - current).sum(-1)
            keep = dist < best
            nearest[keep] = candidate[keep]
            best[keep] = dist[keep]
            if abs(dx) + abs(dy) == 1:
                cardinal.append(candidate)
    pred["spatial_nearest"] = nearest.reshape(-1, 96).astype(np.float32)
    pred["spatial_bilinear"] = np.mean(cardinal, axis=0).reshape(-1, 96).astype(np.float32)
    # Eight symmetric ring samples: OLS plane intercept at centre equals their mean.
    pred["spatial_local_linear"] = ring(current).reshape(-1, 96).astype(np.float32)
    if len(condition):
        ref = reference(current, condition, False)
        pred["reference_blend"] = ((current + ref) / 2).reshape(-1, 96).astype(np.float32)
        pred["reference_neighbor_corrected"] = (ref + ring(current - ref)).reshape(-1, 96).astype(np.float32)
    # Global phase-correlation alignment on current scalar token norm; low confidence is recorded.
    scalar = np.linalg.norm(current, axis=-1).astype(np.float32)
    aligned = []
    confidence = []
    for ti in range(shape[0]):
        target = scalar[ti]
        sources = [j for j in [ti - 1, ti + 1] if 0 <= j < shape[0]]
        vals = []
        for tj in sources:
            shift, response = cv2.phaseCorrelate(scalar[tj], target)
            valid = np.isfinite(shift).all() and response >= 0.1 and max(abs(shift[0]), abs(shift[1])) <= 4
            confidence.append((ti, tj, float(response), bool(valid), list(shift)))
            if not valid:
                vals.append(current[tj])
                continue
            matrix = np.array([[1, 0, shift[0]], [0, 1, shift[1]]], np.float32)
            vals.append(
                cv2.warpAffine(
                    current[tj].astype(np.float32),
                    matrix,
                    (shape[2], shape[1]),
                    flags=cv2.INTER_LINEAR,
                    borderMode=cv2.BORDER_REFLECT_101,
                )
            )
        aligned.append(np.mean(vals, axis=0))
    pred["temporal_motion"] = np.array(aligned, dtype=np.float32).reshape(-1, 96)
    return pred, confidence


def features(scene, k, variant, drafts=None):
    f = WORK / "data" / scene
    g = json.loads((f / "geometry.json").read_text())
    shape = (g["num_latent_frames"], 24, 42)
    if drafts is None:
        drafts = np.load(f / "drafts_raw.npy", mmap_mode="r")
    current = drafts[k - 1].astype(np.float32)
    grid = current.reshape(*shape, 96)
    previous = np.zeros_like(current) if k == 1 else current - drafts[k - 2]
    tt, yy, xx = np.meshgrid(
        np.linspace(0, 1, shape[0]),
        np.linspace(0, 1, 24),
        np.linspace(0, 1, 42),
        indexing="ij",
    )
    coords = np.stack([tt, yy, xx], -1).reshape(-1, 3).astype(np.float32)
    hidden = np.load(PRIOR / "features" / scene / f"k{k}_hidden64.npy")
    base = [
        current,
        previous,
        hidden,
        coords,
        np.full((len(current), 1), [1, 0.947368443, 0.857142866][k - 1], np.float32),
    ]
    if variant != "self":
        if "spatial" in variant:
            base.extend([(ring(grid) - grid).reshape(-1, 96).astype(np.float32)])
        if "reference" in variant:
            condition = np.load(f / "condition_rows.npy")
            ref = reference(grid, condition, False).reshape(-1, 96) if len(condition) else current.copy()
            base.extend(
                [
                    (ref - current).astype(np.float32),
                    np.full((len(current), 1), bool(len(condition)), np.float32),
                ]
            )
        if "temporal" in variant:
            base.append((temporal(grid, "mean") - grid).reshape(-1, 96).astype(np.float32))
    return np.concatenate(base, axis=1)
