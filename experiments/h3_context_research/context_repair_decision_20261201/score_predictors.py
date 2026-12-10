"""Paired submission risks, whole-scene LOSO gains and block-bootstrap intervals."""

import json

import numpy as np
from common import SCENES, WORK, csv_rows, write


def block_ci(values, mask, shape):
    # Contiguous four-latent-frame blocks; bootstrap units carry exact token counts.
    t, _h, _w = shape
    v = values.reshape(shape)
    m = mask.reshape(shape)
    s = []
    n = []
    for start in range(0, t, 4):
        mm = m[start : start + 4]
        s.append(float(v[start : start + 4][mm].sum()))
        n.append(int(mm.sum()))
    s = np.array(s)
    n = np.array(n)
    rng = np.random.default_rng(4117)
    ids = rng.integers(len(s), size=(1000, len(s)))
    num = s[ids].sum(1)
    den = n[ids].sum(1)
    valid = den > 0
    return [float(x) for x in np.quantile(num[valid] / den[valid], [0.025, 0.975])], int(valid.sum())


def main():
    rows = []
    for scene in SCENES:
        f = WORK / "data" / scene
        drafts = np.load(f / "drafts_raw.npy").astype(float)
        g = json.loads((f / "geometry.json").read_text())
        shape = (g["num_latent_frames"], 24, 42)
        for k in [1, 2, 3]:
            risk = dict(np.load(f / f"risk_k{k}.npz"))
            den = float(risk["denominator"])
            mu = risk["mu"].astype(float)
            v = risk["V"]
            direct = risk["R_direct"]
            bias = risk["B"]
            masks = dict(np.load(f / f"groups_k{k}.npz"))
            metrics = {}
            for path in sorted((f / f"predictions_k{k}").glob("*.npy")):
                name = path.stem
                z = np.load(path).astype(float)
                diff = z - mu
                err = np.square(diff).sum(1) / den
                branchrisk = v + err
                gain = direct - branchrisk
                denseerr = np.square(z - drafts[-1]).sum(1) / den
                residual = z - drafts[k - 1]
                arrays = {
                    "error_mean": err,
                    "expected_branch_risk": branchrisk,
                    "dense_error": denseerr,
                    "gain": gain,
                    "latentL1_mean": abs(diff).mean(1) / np.sqrt(den),
                    "latentL2_mean": np.sqrt(err),
                }
                metrics.update({name + "__" + key: val for key, val in arrays.items()})
                for group, mask in masks.items():
                    count = int(mask.sum())
                    if not count:
                        continue
                    mean_gain = float(gain[mask].mean())
                    ci, repeats = block_ci(gain, mask, shape)
                    row = {
                        "classification": "LOSO predictor dense oracle analysis" if name.startswith("ridge_") else "dense oracle analysis",
                        "scene": scene,
                        "k": k,
                        "method": name,
                        "group": group,
                        "tokens": count,
                        "fraction_all": count / len(mask),
                        "direct_expected_risk": float(direct[mask].mean()),
                        "oracle_expected_risk": float(v[mask].mean()),
                        "expected_risk": float(branchrisk[mask].mean()),
                        "error_to_mean": float(err[mask].mean()),
                        "latent_L1": float(arrays["latentL1_mean"][mask].mean()),
                        "latent_L2": float(arrays["latentL2_mean"][mask].mean()),
                        "dense_error": float(denseerr[mask].mean()),
                        "relative_gain": mean_gain / max(float(direct[mask].mean()), 1e-15),
                        "oracle_recovery": mean_gain / max(float(bias[mask].mean()), 1e-15),
                        "gain": mean_gain,
                        "gain_CI_low": ci[0],
                        "gain_CI_high": ci[1],
                        "bootstrap_valid": repeats,
                        "CI_unit": "4latentframe contiguous blocks",
                        "residual_bias_norm": float(np.linalg.norm(diff[mask].mean(0)) / np.sqrt(den)),
                        "residual_error_trace_variance": float(diff[mask].var(0).sum() / den),
                        "predicted_residual_mean_norm": float(np.linalg.norm(residual[mask].mean(0)) / np.sqrt(den)),
                        "predicted_residual_trace_variance": float(residual[mask].var(0).sum() / den),
                        "uses_future_input": name == "oracle",
                        "selection_uses_future": True,
                    }
                    rows.append(row)
            np.savez_compressed(f / f"predictor_scores_k{k}.npz", **metrics)
            print("SCORES_DONE", scene, k, len(metrics), flush=True)
    write(WORK / "predictor_metrics.json", rows)
    csv_rows(WORK / "predictor_metrics.csv", rows)
    write(WORK / "metrics.json", rows)
    csv_rows(WORK / "metrics.csv", rows)
    print("SCORING_COMPLETE", len(rows), flush=True)


if __name__ == "__main__":
    main()
