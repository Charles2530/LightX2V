"""Actual direct/repair/active fractions by decision and fixed region."""

import json

import numpy as np
import torch
from common import WORK, csv_rows, write


def main():
    rows = []
    for path in (WORK / "jobs").glob("*/*/replay_state.pt"):
        meta = json.loads((path.parent / "job.json").read_text())
        state = torch.load(path, map_location="cpu", weights_only=False)
        when = state["freeze_at"].numpy()
        action = state["action"].numpy()
        regions = dict(np.load(WORK / "data" / meta["scene"] / "regions.npz"))
        for k in [1, 2, 3]:
            for region, mask in regions.items():
                committed = (when > 0) & (when <= k)
                rows.append(
                    {
                        "scene": meta["scene"],
                        "method": meta["method"],
                        "target_budget": meta["target_budget"],
                        "decision_forward": k,
                        "region": region,
                        "tokens": int(mask.sum()),
                        "direct": float((committed[mask] & (action[mask] == 1)).mean()),
                        "repair": float((committed[mask] & (action[mask] == 2)).mean()),
                        "active": float((~committed[mask]).mean()),
                    }
                )
    write(WORK / "action_curves.json", rows)
    csv_rows(WORK / "action_curves.csv", rows)
    print("ACTION_CURVES_COMPLETE", len(rows), flush=True)


if __name__ == "__main__":
    main()
