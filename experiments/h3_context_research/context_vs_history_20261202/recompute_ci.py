"""Temporal-block intervals with token-count weighting when active masks vary by frame."""

import csv

import numpy as np
import torch
from common import WORK, csv_rows, region_masks

rng = np.random.default_rng(20261202)
rows = list(csv.DictReader((WORK / "offline_metrics.csv").open()))
for row in rows:
    scene = row["scene"]
    k = int(row["k"])
    region = row["region"]
    p = WORK / "data" / scene
    d = np.load(p / "drafts_raw.npy")
    t = np.load(p / f"target_k{k}.npz")
    n = len(d[0])
    shape = (n // 1008, 24, 42)
    regions = region_masks(scene, shape)
    native = torch.load(p / "native_masks.pt", weights_only=True)
    score = ((d[k - 1] - d[k - 2]) ** 2).sum(1)
    score[native["freeze_at"].numpy() < k] = 0
    regions["large_low"] = (score >= np.quantile(score, 0.75)) & (t["V"] <= np.quantile(t["V"], 0.25))
    remaining = native["remaining"][k].numpy()
    mask = regions[region] & remaining
    assert int(row["tokens"]) == int(mask.sum()), (scene, k, region)
    err = np.load(p / f"errors_k{k}.npz")[row["method"]]
    ids = np.flatnonzero(mask)
    frame = ids // 1008
    ts = np.unique(frame)
    sums = np.array([err[ids[frame == tm]].sum(dtype=np.float64) for tm in ts])
    counts = np.array([(frame == tm).sum() for tm in ts])
    picks = rng.integers(len(ts), size=(1000, len(ts)))
    boot = sums[picks].sum(1) / counts[picks].sum(1)
    row["ci_low"] = float(np.quantile(boot, 0.025))
    row["ci_high"] = float(np.quantile(boot, 0.975))
    row["ci_method"] = "1000 latent-frame blocks with token-count weights"
csv_rows(WORK / "offline_metrics.csv", rows)
print("CI_RECOMPUTED", len(rows), flush=True)
