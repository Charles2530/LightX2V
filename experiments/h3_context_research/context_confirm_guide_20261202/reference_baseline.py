"""Strong SF-style first-forward all-reference nearest-distance baseline, native Gaussian smoothing."""

import argparse
import json

import numpy as np
from common import SEEDS, SPLITS, WORK, csv_rows, region_masks, write

from lightx2v.models.schedulers.minimax_h3.token_saturation import _min_distance, smooth_scores
from runtime import torch


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    if a.test:
        assert (WORK / "frozen_parameters.json").exists()
    levels = json.loads((WORK / "tolerances.json").read_text())["values"]["1"]
    data = []
    for split in ["test"] if a.test else ["train", "calibration"]:
        for scene in SPLITS[split]:
            for seed in SEEDS:
                tr = torch.load(WORK / "trajectories" / scene / f"seed_{seed}/trajectory.pt", weights_only=True, map_location="cpu")
                d = tr["drafts"][0].cuda()
                cond = tr["condition"].cuda()
                shape = (tr["geometry"]["num_latent_frames"], 24, 42)
                if len(cond):
                    score = _min_distance(d, cond) / d.norm(dim=1).median()
                    score = smooth_scores(score.reshape(shape), 1.0, 1.0).reshape(-1).cpu().numpy()
                else:
                    score = np.full(len(d), 1e6, np.float32)
                err = np.load(WORK / "analysis" / scene / f"seed_{seed}/k1.npz")["A0_error"]
                np.savez(WORK / "analysis" / scene / f"seed_{seed}/a1_native.npz", score=score, error=err)
                data.append((split, scene, seed, shape, score, err))
    if not a.test:
        score = np.concatenate([x[4] for x in data if x[0] == "calibration"])
        err = np.concatenate([x[5] for x in data if x[0] == "calibration"])
        order = np.argsort(score, kind="stable")
        cuts = []
        for tol in levels:
            precision = np.cumsum(err[order] <= tol) / np.arange(1, len(order) + 1)
            ok = np.flatnonzero((precision >= 0.95) & (np.arange(len(order)) >= 255) & (score[order] < 1e5))
            cuts.append(float(score[order[ok[-1]]]) if len(ok) else -1e9)
        write(
            WORK / "a1_native_thresholds.json",
            dict(
                thresholds=cuts,
                tolerances=levels,
                score="min all reference L2 / visible median draft norm; native Gaussian sigma1 active-only; native redundancy baseline",
                selection="calibration only",
            ),
        )
    else:
        cuts = json.loads((WORK / "a1_native_thresholds.json").read_text())["thresholds"]
    rows = []
    for split, scene, seed, shape, score, err in data:
        for point, (cut, tol) in enumerate(zip(cuts, levels)):
            accepted = score <= cut
            good = err <= tol
            for region, mask in region_masks(scene, shape).items():
                m = accepted & mask
                rows.append(
                    dict(
                        split=split,
                        scene=scene,
                        seed=seed,
                        point=point,
                        method="A1_native",
                        region=region,
                        tokens=int(mask.sum()),
                        accepted=int(m.sum()),
                        fraction_full=float(m.sum() / len(err)),
                        precision=float(good[m].mean()) if m.any() else None,
                        threshold=cut,
                        tolerance=tol,
                        classification="offline native redundancy baseline; no speed claim",
                    )
                )
    csv_rows(WORK / ("a1_native_test.csv" if a.test else "a1_native_development.csv"), rows)
    print("NATIVE_REFERENCE_DONE", len(rows), cuts, flush=True)


if __name__ == "__main__":
    main()
