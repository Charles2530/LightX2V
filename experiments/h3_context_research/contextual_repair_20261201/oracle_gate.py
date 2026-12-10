"""Oracle-only diagnostic gate before learning; never consumed by the predictor."""

import numpy as np
from common import SCENES, WORK, quadrants, write


def main():
    rows = []
    for scene in SCENES:
        f = WORK / "data" / scene
        drafts = np.load(f / "drafts_raw.npy").astype(float)
        regions = dict(np.load(f / "regions.npz"))
        for k in [1, 2, 3]:
            d = dict(np.load(f / f"k{k}.npz"))
            mask = quadrants(d["S"], d["V"], True)["S_high_V_low"]
            error = np.square(drafts[-1] - d["mean"]).sum(1) / d["denominator"]
            gain = d["L"] - error
            for region, rm in regions.items():
                selected = mask & rm
                if selected.sum() < 2:
                    continue
                g = gain[selected]
                mean = float(g.mean())
                se = float(g.std(ddof=1) / np.sqrt(len(g)))
                direct = float(d["L"][selected].mean())
                rows.append(
                    {
                        "scene": scene,
                        "k": k,
                        "region": region,
                        "tokens": int(selected.sum()),
                        "direct": direct,
                        "oracle": float(error[selected].mean()),
                        "relative_gain": mean / direct,
                        "gain_CI_low": mean - 1.96 * se,
                        "pass_oracle": bool(mean - 1.96 * se > 0 and mean / direct > 0.1),
                    }
                )
    write(
        WORK / "oracle_gate.json",
        {
            "criterion": "exploratory >10% mean error reduction and positive token CI; token dependence does not prove cross-prompt significance",
            "rows": rows,
            "enter_hidden_capture": any(r["pass_oracle"] for r in rows),
        },
    )
    print("ORACLE_GATE_COMPLETE", any(r["pass_oracle"] for r in rows), flush=True)


if __name__ == "__main__":
    main()
