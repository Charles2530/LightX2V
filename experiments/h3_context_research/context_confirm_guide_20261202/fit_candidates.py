"""Train on4prompts only; tolerances and verifier cuts on4calibration prompts; never test."""

import argparse

import numpy as np
import torch
from candidates import candidates, fit, predict, raw_features, verifier_features
from common import SEEDS, SPLITS, WORK, csv_rows, region_masks, write


def load(scene, seed):
    t = torch.load(WORK / "trajectories" / scene / f"seed_{seed}/trajectory.pt", weights_only=True, map_location="cpu")
    g = t["geometry"]
    return t, (g["num_latent_frames"], g["latent_height"] // 2, g["latent_width"] // 2)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--evaluate-test", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(8)
    torch.set_grad_enabled(False)
    models = {}
    metrics = []
    caldata = {}
    denoms = {}
    if not a.evaluate_test:
        for k in [1, 2, 3]:
            models[k] = {}
            for method in ["A3", "A4"]:
                xs = []
                ys = []
                for scene in SPLITS["train"]:
                    for seed in SEEDS:
                        t, shape = load(scene, seed)
                        d = t["drafts"]
                        x = raw_features(d[:k], k, t["condition"], shape, method)
                        ids = torch.linspace(0, len(x) - 1, 6000).long()
                        xs.append(x[ids])
                        ys.append((d[3] - d[k - 1])[ids])
                model = fit(torch.cat(xs), torch.cat(ys))
                models[k][method] = model
            models[k]["A5"] = models[k]["A4"]  # wrong reference control uses identical trained head
            torch.save(models[k], WORK / f"models_k{k}.pt")
            print("TRAINED", k, flush=True)
    else:
        assert (WORK / "frozen_parameters.json").exists()
        models = {k: torch.load(WORK / f"models_k{k}.pt", weights_only=False) for k in [1, 2, 3]}
    splits = ["test"] if a.evaluate_test else ["train", "calibration"]
    for split in splits:
        for scene in SPLITS[split]:
            for seed in SEEDS:
                t, shape = load(scene, seed)
                d = t["drafts"]
                folder = WORK / "analysis" / scene / f"seed_{seed}"
                folder.mkdir(parents=True, exist_ok=True)
                for k in [1, 2, 3]:
                    vals, match, scale = candidates(d[:k], k, t["condition"], shape, models[k])
                    regions = region_masks(scene, shape)
                    norm = float(scale)
                    save = {}
                    error = {}
                    for method, value in vals.items():
                        e = (value - d[3]).square().mean(1) / scale
                        error[method] = e
                        vf = verifier_features(d[k - 1], d[k - 2] if k > 1 else None, value, match, scale)
                        save[method] = value.numpy()
                        save[method + "_error"] = e.numpy()
                        save[method + "_verifier"] = vf.numpy()
                        if split == "train":
                            ids = torch.linspace(0, len(d[0]) - 1, 6000).long()
                            caldata.setdefault((k, method), [[], []])
                            caldata[(k, method)][0].append(vf[ids])
                            caldata[(k, method)][1].append(torch.log1p(e[ids])[:, None])
                        if split == "calibration" and method == "A0":
                            denoms.setdefault(k, []).append(e)
                        for region, mask in regions.items():
                            metrics.append(
                                {
                                    "split": split,
                                    "scene": scene,
                                    "seed": seed,
                                    "k": k,
                                    "method": method,
                                    "region": region,
                                    "n": int(mask.sum()),
                                    "normalized_mean_channels_squaredL2": float(e[mask].mean()),
                                    "raw_mean_channels_squaredL2": float(e[mask].mean() * scale),
                                    "reference": bool(len(t["condition"])),
                                    "classification": "dense4step offline analysis",
                                }
                            )
                    for name, value in match.items():
                        if name not in ["reference", "same_reference"]:
                            save["match_" + name] = value.numpy()
                    save["scale"] = norm
                    np.savez(folder / f"k{k}.npz", **save)
                    print("CANDIDATES", split, scene, seed, k, flush=True)
    if not a.evaluate_test:
        verifiers = {}
        for (k, m), (x, y) in caldata.items():
            verifiers.setdefault(k, {})[m] = fit(torch.cat(x), torch.cat(y), 0.1)
        torch.save(verifiers, WORK / "verifiers.pt")
        anchor = torch.cat(denoms[3])
        levels = [float(torch.quantile(anchor, q)) for q in [0.10, 0.25, 0.50]]
        tolerances = {str(k): levels for k in [1, 2, 3]}
        write(
            WORK / "tolerances.json",
            {
                "calibration_direct_error_quantiles": [0.1, 0.25, 0.5],
                "values": tolerances,
                "normalization": "per-token mean-channel MSE / current draft norm median squared divided96; scale fixed across candidates at same decision",
            },
        )
        cover = []
        thresholds = {}
        for k in [1, 2, 3]:
            thresholds[k] = {}
            for method, vm in verifiers[k].items():
                scores = []
                errs = []
                for scene in SPLITS["calibration"]:
                    for seed in SEEDS:
                        v = np.load(WORK / "analysis" / scene / f"seed_{seed}" / f"k{k}.npz")
                        e = torch.from_numpy(v[method + "_error"])
                        x = torch.from_numpy(v[method + "_verifier"])
                        score = x[:, 4] if method == "A1" else predict(x, vm).flatten()
                        scores.append(score)
                        errs.append(e)
                score = torch.cat(scores)
                err = torch.cat(errs)
                order = score.argsort(stable=True)
                thresholds[k][method] = []
                for point, tol in enumerate(tolerances[str(k)]):
                    good = err <= tol
                    precision = good[order].float().cumsum(0) / torch.arange(1, len(order) + 1)
                    valid = ((precision >= 0.95) & (torch.arange(len(order)) >= 255)).nonzero().flatten()
                    threshold = float(score[order[valid[-1]]]) if len(valid) else -1e9
                    thresholds[k][method].append(threshold)
                    accepted = score <= threshold
                    cover.append(
                        {
                            "k": k,
                            "method": method,
                            "point": point,
                            "tolerance": tol,
                            "threshold": threshold,
                            "coverage": float(accepted.float().mean()),
                            "precision": float(good[accepted].float().mean()) if accepted.any() else None,
                            "accepted": int(accepted.sum()),
                            "classification": "calibration only; not test result",
                        }
                    )
        write(WORK / "thresholds.json", thresholds)
        csv_rows(WORK / "calibration_coverage.csv", cover)
    csv_rows(WORK / ("test_candidate_metrics.csv" if a.evaluate_test else "candidate_metrics.csv"), metrics)


if __name__ == "__main__":
    main()
