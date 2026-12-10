"""Block uncertainty, method-source rankings and original-risk table enrichment."""

import json

import numpy as np
from common import SCENES, WORK, csv_rows, write


def main():
    risk = json.loads((WORK / "risk_metrics.json").read_text())
    for scene in SCENES:
        f = WORK / "data" / scene
        g = json.loads((f / "geometry.json").read_text())
        shape = (g["num_latent_frames"], 24, 42)
        for k in [1, 2, 3]:
            d = np.load(f / f"risk_k{k}.npz")
            b = d["B"].reshape(shape)
            masks = np.load(f / f"groups_k{k}.npz")
            for row in [r for r in risk if r["scene"] == scene and r["k"] == k]:
                for oldkey in [
                    "B_diff_tokenCI_low",
                    "B_diff_tokenCI_high",
                    "bootstrap_draw_cap",
                ]:
                    row.pop(oldkey, None)
                mask = masks[row["group"]].reshape(shape)
                n = int(mask.sum())
                if not n or n == mask.size:
                    continue
                sums = []
                counts = []
                rsums = []
                rcounts = []
                for start in range(0, shape[0], 4):
                    m = mask[start : start + 4]
                    v = b[start : start + 4]
                    sums.append(v[m].sum())
                    counts.append(m.sum())
                    rsums.append(v[~m].sum())
                    rcounts.append((~m).sum())
                sums, counts, rsums, rcounts = map(np.array, [sums, counts, rsums, rcounts])
                rng = np.random.default_rng(812)
                ids = rng.integers(len(sums), size=(1000, len(sums)))
                nc = counts[ids].sum(1)
                nr = rcounts[ids].sum(1)
                valid = (nc > 0) & (nr > 0)
                delta = sums[ids].sum(1)[valid] / nc[valid] - rsums[ids].sum(1)[valid] / nr[valid]
                row["B_difference_rest"] = float(b[mask].mean() - b[~mask].mean())
                row["B_diff_blockCI_low"], row["B_diff_blockCI_high"] = [float(x) for x in np.quantile(delta, [0.025, 0.975])]
                row["B_diff_block_bootstrap_valid"] = int(valid.sum())
                row["B_diff_blockCI_unit"] = "4consecutive latent frames"
    write(WORK / "risk_metrics.json", risk)
    csv_rows(WORK / "risk_metrics.csv", risk)
    write(WORK / "risk_by_region.json", [r for r in risk if r["group"] != "all"])
    csv_rows(WORK / "risk_by_region.csv", [r for r in risk if r["group"] != "all"])
    predictors = json.loads((WORK / "predictor_metrics.json").read_text())
    allrows = [dict(row_type="risk_summary", **r) for r in risk] + [dict(row_type="submission_error", **r) for r in predictors]
    csv_rows(WORK / "metrics.csv", allrows)
    write(WORK / "metrics.json", allrows)
    rank = []
    for scene in SCENES:
        for method in sorted({r["method"] for r in predictors if r["method"].startswith("ridge_")}):
            rr = [r for r in predictors if r["scene"] == scene and r["method"] == method and r["group"] == "large_low"]
            weight = sum(r["tokens"] for r in rr)
            gain = sum(r["gain"] * r["tokens"] for r in rr) / weight
            direct = sum(r["direct_expected_risk"] * r["tokens"] for r in rr) / weight
            oracle = sum(r["oracle_expected_risk"] * r["tokens"] for r in rr) / weight
            rank.append(
                {
                    "scene": scene,
                    "method": method,
                    "tokens_across_decisions": weight,
                    "direct_risk": direct,
                    "gain": gain,
                    "relative_gain": gain / direct,
                    "oracle_recovery": gain / (direct - oracle),
                }
            )
    write(WORK / "source_ranking.json", rank)
    csv_rows(WORK / "source_ranking.csv", rank)
    print("SUPPLEMENT_COMPLETE", len(allrows), flush=True)


if __name__ == "__main__":
    main()
