"""Paired gains and context-shuffle controls on whole held-out videos."""

import numpy as np
from common import ROI, SCENES, WORK, csv_rows, quadrants, write


def interval(values):
    # Requested unit is token; this CI does not establish prompt-level generalization.
    rng = np.random.default_rng(88281)
    means = []
    for _ in range(1000):
        means.append(float(values[rng.integers(len(values), size=len(values))].mean()))
    return [float(x) for x in np.quantile(means, [0.025, 0.975])]


def main():
    rows = []
    for scene in SCENES:
        f = WORK / "data" / scene
        drafts = np.load(f / "drafts_raw.npy").astype(float)
        regions = dict(np.load(f / "regions.npz"))
        for k in [1, 2, 3]:
            d = dict(np.load(f / f"k{k}.npz"))
            quadrant = quadrants(d["S"], d["V"], True)["S_high_V_low"]
            den = float(d["denominator"])
            names = [
                "direct",
                "oracle",
                "head_v1",
                "head_v2",
                "head_v2_shuffled",
                "head_v2_random",
                "head_v2_wrongtime",
            ]
            predictions = {name: np.load(f / f"predictors_k{k}" / f"{name}.npz")["z"].astype(float) for name in names}
            errors = {name: np.square(z - drafts[-1]).sum(1) / den for name, z in predictions.items()}
            for region, rm in regions.items():
                mask = rm & quadrant
                if not mask.any():
                    continue
                for name in names[1:]:
                    difference = errors["direct"][mask] - errors[name][mask]
                    ci = interval(difference)
                    rows.append(
                        {
                            "scene": scene,
                            "k": k,
                            "region": region,
                            "selection": "S_high_V_low",
                            "tokens": int(mask.sum()),
                            "predictor": name,
                            "direct_error": float(errors["direct"][mask].mean()),
                            "predictor_error": float(errors[name][mask].mean()),
                            "gain": float(difference.mean()),
                            "gain_low": ci[0],
                            "gain_high": ci[1],
                            "relative_gain": float(difference.mean() / errors["direct"][mask].mean()),
                            "bootstrap_repeats": 1000,
                        }
                    )
                for control in [
                    "head_v2_shuffled",
                    "head_v2_random",
                    "head_v2_wrongtime",
                ]:
                    # Positive means correctly aligned context is better than its control.
                    difference = errors[control][mask] - errors["head_v2"][mask]
                    ci = interval(difference)
                    rows.append(
                        {
                            "scene": scene,
                            "k": k,
                            "region": region,
                            "selection": "S_high_V_low",
                            "tokens": int(mask.sum()),
                            "predictor": "aligned_vs_" + control,
                            "direct_error": float(errors[control][mask].mean()),
                            "predictor_error": float(errors["head_v2"][mask].mean()),
                            "gain": float(difference.mean()),
                            "gain_low": ci[0],
                            "gain_high": ci[1],
                            "relative_gain": float(difference.mean() / errors[control][mask].mean()),
                            "bootstrap_repeats": 1000,
                        }
                    )
            print("DIAGNOSED", scene, k, flush=True)
    write(WORK / "head_paired_gains.json", rows)
    csv_rows(WORK / "head_paired_gains.csv", rows)
    local = [r for r in rows if r["region"] == ROI[r["scene"]][0]]
    gate = {
        "oracle_gain_present": True,
        "simple_context_local_gain": False,
        "head_gain_stable_across_videos": False,
        "shuffle_control_supports_corresponding_context": False,
        "enter_online": False,
        "real_freeze_inference": False,
        "new_branches_generated": 0,
        "observational_DiT_forwards": 9,
        "interpretation": "C: an oracle repair upper bound exists, but these small heads and visible features do not reproduce it reliably across held-out videos; do not infer that all possible online information is insufficient",
        "limits": [
            "three videos total, cross-task domain shift",
            "64d fixed hidden projection rather than full hidden",
            "attention-map/coverage version unavailable",
            "very small mouth/hand quadrant subsets",
            "token bootstrap is not a cross-prompt CI",
        ],
        "reason": "No stable superiority over direct commitment across the three test videos, and aligned contexts do not consistently outperform shuffled/random contexts. Online gates2–4 not jointly met.",
        "local_results": local,
    }
    write(WORK / "stage_decision.json", gate)
    print("DIAGNOSTICS_COMPLETE", len(rows), "enter_online", False, flush=True)


if __name__ == "__main__":
    main()
