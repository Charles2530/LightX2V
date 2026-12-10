"""Candidate new/harmed precision and complete train/cal/test tolerance coverage curves."""

import argparse
import json

import numpy as np
import torch
from candidates import predict
from common import SEEDS, SPLITS, WORK, csv_rows, region_masks


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--test", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(8)
    levels = json.loads((WORK / "tolerances.json").read_text())["values"]
    thresholds = json.loads((WORK / "thresholds.json").read_text())
    verifiers = torch.load(WORK / "verifiers.pt", weights_only=False)
    rows = []
    curves = []
    for split in ["test"] if a.test else ["train", "calibration"]:
        for scene in SPLITS[split]:
            for seed in SEEDS:
                tr = torch.load(WORK / "trajectories" / scene / f"seed_{seed}/trajectory.pt", weights_only=True, map_location="cpu")
                shape = (tr["geometry"]["num_latent_frames"], 24, 42)
                regions = region_masks(scene, shape)
                for k in [1, 2, 3]:
                    ar = np.load(WORK / "analysis" / scene / f"seed_{seed}" / f"k{k}.npz")
                    regions = region_masks(scene, shape)
                    bg = regions["background"]
                    nonanchor = np.ones(shape, bool)
                    if len(tr["condition"]):
                        nonanchor[0] = False
                        if len(tr["condition"]) > 1008:
                            nonanchor[-1] = False
                        regions["all_excluding_keyframe_times"] = nonanchor.reshape(-1)
                        regions["background_excluding_keyframe_times"] = bg & nonanchor.reshape(-1)
                    disp = ar["match_displacement"]
                    cycle = ar["match_cycle"]
                    structure = ar["match_structure"]
                    regions.update(
                        background_static=bg & (disp < 0.5) & (cycle <= 1), background_displaced=bg & (disp >= 0.5) & (cycle <= 1), background_occluded_proxy=bg & ((cycle > 1) | (structure > 1))
                    )
                    reference = tr["condition"]
                    texture = torch.zeros(len(bg))
                    if len(reference):
                        anchors = reference.reshape(-1, 24, 42, 96)
                        variance = anchors.var(-1, unbiased=False).mean(0).numpy()
                        texture = np.broadcast_to(variance, shape).reshape(-1)
                        regions["background_textured"] = bg & (texture >= np.quantile(texture[bg], 0.5))
                    names = [name[:-6] for name in ar.files if name.endswith("_error")]
                    baseline = ar["A0_error"]
                    n = len(baseline)
                    for name in names:
                        err = ar[name + "_error"]
                        vf = torch.from_numpy(ar[name + "_verifier"])
                        score = vf[:, 4].numpy() if name == "A1" else predict(vf, verifiers[k][name]).flatten().numpy()
                        for point, tol in enumerate(levels[str(k)]):
                            good = err <= tol
                            basegood = baseline <= tol
                            new = (~basegood) & good
                            harm = basegood & (~good)
                            accepted = score <= thresholds[str(k)][name][point]
                            for region, mask in regions.items():
                                selected = accepted & mask
                                nn = int(mask.sum())
                                newcount = int((new & mask).sum())
                                harmcount = int((harm & mask).sum())
                                selectednew = int((new & selected).sum())
                                rows.append(
                                    {
                                        "split": split,
                                        "scene": scene,
                                        "seed": seed,
                                        "k": k,
                                        "method": name,
                                        "point": point,
                                        "region": region,
                                        "tokens": nn,
                                        "tolerance": tol,
                                        "candidate_good_fraction": float(good[mask].mean()) if nn else None,
                                        "direct_good_fraction": float(basegood[mask].mean()) if nn else None,
                                        "new_qualified": newcount,
                                        "harmed": harmcount,
                                        "net_new": newcount - harmcount,
                                        "net_fraction_full": (newcount - harmcount) / n,
                                        "verified_accept": int(selected.sum()),
                                        "verified_fraction_full": float(selected.sum() / n),
                                        "verified_precision": float(good[selected].mean()) if selected.any() else None,
                                        "verified_new_qualified": selectednew,
                                        "verified_false_accept": int(((~good) & selected).sum()),
                                        "reference": bool(len(tr["condition"])),
                                        "classification": "offline dense4step; candidates evaluated vs same-seed final",
                                    }
                                )
                        # Full coverage/error curve at21cuts, no test threshold selection.
                        order = np.argsort(score, kind="stable")
                        for fraction in np.linspace(0.001, 0.5, 21):
                            count = max(1, int(n * fraction))
                            ids = order[:count]
                            curves.append(
                                {
                                    "split": split,
                                    "scene": scene,
                                    "seed": seed,
                                    "k": k,
                                    "method": name,
                                    "coverage": count / n,
                                    "error_mean": float(err[ids].mean()),
                                    "error_p95": float(np.quantile(err[ids], 0.95)),
                                    "precision_strict": float((err[ids] <= levels[str(k)][0]).mean()),
                                    "precision_middle": float((err[ids] <= levels[str(k)][1]).mean()),
                                    "precision_loose": float((err[ids] <= levels[str(k)][2]).mean()),
                                    "classification": "curve evaluation only; thresholds never picked on test",
                                }
                            )
    csv_rows(WORK / ("test_coverage.csv" if a.test else "development_coverage.csv"), rows)
    csv_rows(WORK / ("test_coverage_curves.csv" if a.test else "development_coverage_curves.csv"), curves)
    print("COVERAGE_DONE", len(rows), len(curves))


if __name__ == "__main__":
    main()
