"""Per-layer and macro averages from exact sampled-query contribution norms."""

import csv
import json
from pathlib import Path

import numpy as np

WORK = Path(__file__).resolve().parent
NAMES = ["self", "neighbors", "same_frame_other", "other_frames", "reference", "audio", "text"]


def main():
    rows = []
    for id_ in ["T04_TEXT", "I02_FACE", "F01_CLAP"]:
        folder = WORK / id_ / "sources"
        q = np.load(folder / "queries.npz")
        arrays = []
        for layer in [0, 10, 20, 49]:
            x = np.load(folder / f"layer_{layer}_fractions.npy")
            arrays.append(x)
            for group, m in [("early", q["stable"]), ("late", ~q["stable"])] + [(r, q["regions"] == r) for r in np.unique(q["regions"])]:
                row = dict(id=id_, layer=layer, group=group, n=int(m.sum()))
                row.update({name: float(value) for name, value in zip(NAMES, x[m].mean(0))})
                rows.append(row)
        x = np.stack(arrays).mean(0)
        for group, m in [("early", q["stable"]), ("late", ~q["stable"])] + [(r, q["regions"] == r) for r in np.unique(q["regions"])]:
            row = dict(id=id_, layer="mean", group=group, n=int(m.sum()))
            row.update({name: float(value) for name, value in zip(NAMES, x[m].mean(0))})
            rows.append(row)
    out = WORK / "analysis"
    (out / "sources.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
    with (out / "sources.csv").open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    for r in rows:
        if r["layer"] == "mean":
            print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
