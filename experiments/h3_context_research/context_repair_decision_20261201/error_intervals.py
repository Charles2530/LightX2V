"""1000 temporal-block bootstrap intervals for prediction errors, not just gains."""

import json

import numpy as np
from common import SCENES, WORK, csv_rows, write
from score_predictors import block_ci


def main():
    rows = json.loads((WORK / "predictor_metrics.json").read_text())
    for scene in SCENES:
        f = WORK / "data" / scene
        g = json.loads((f / "geometry.json").read_text())
        shape = (g["num_latent_frames"], 24, 42)
        for k in [1, 2, 3]:
            d = np.load(f / f"predictor_scores_k{k}.npz")
            masks = np.load(f / f"groups_k{k}.npz")
            for r in [r for r in rows if r["scene"] == scene and r["k"] == k]:
                mask = masks[r["group"]]
                for key, metric in [
                    ("expected_branch_risk", "expected_risk"),
                    ("error_mean", "error_to_mean"),
                ]:
                    values = d[r["method"] + "__" + key]
                    ci, valid = block_ci(values, mask, shape)
                    r[metric + "_CI_low"], r[metric + "_CI_high"] = ci
                    r["error_bootstrap_valid"] = valid
            print("ERROR_CI_DONE", scene, k, flush=True)
    write(WORK / "predictor_metrics.json", rows)
    csv_rows(WORK / "predictor_metrics.csv", rows)
    risk = json.loads((WORK / "risk_metrics.json").read_text())
    combined = [dict(row_type="risk_summary", **r) for r in risk] + [dict(row_type="submission_error", **r) for r in rows]
    write(WORK / "metrics.json", combined)
    csv_rows(WORK / "metrics.csv", combined)
    print("ERROR_INTERVALS_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
