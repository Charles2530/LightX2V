"""Signed paired-intervention variance gains, without clipping negative results."""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from analyze_uncertainty import regions

WORK = Path(__file__).resolve().parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ids", nargs="+", default=["T04_TEXT", "I02_FACE", "F01_CLAP"])
    a = p.parse_args()
    out = WORK / "analysis"
    rows = []
    allmaps = {}
    for id_ in a.ids:
        folder = WORK / id_ / "interventions"
        g = json.loads((WORK / id_ / "geometry.json").read_text())
        shape = (g["num_latent_frames"], g["latent_height"] // 2, g["latent_width"] // 2)
        dense = torch.load(WORK / id_ / "dense_drafts.pt", map_location="cpu", weights_only=True)["snapshots"][-1]["video"][g["num_condition_video_rows"] :].double()
        den = float(dense.norm(dim=1).median().square())
        reg = regions(id_, shape)
        vs = {}
        for variant in ["normal", "audio", "reference", "spatial", "temporal"]:
            paths = sorted(folder.glob(f"{variant}_b*.pt"))
            if not paths:
                continue
            assert len(paths) == 8, (id_, variant, len(paths))
            data = []
            for path in paths:
                d = torch.load(path, map_location="cpu", weights_only=True)
                data.append(d["video"][d["num_condition_video_rows"] :].double())
            vs[variant] = torch.stack(data).var(dim=0, unbiased=True).sum(dim=1).numpy().reshape(shape) / den
        probes = json.loads((folder / "probes.json").read_text())
        pids = np.array([p["index"] for p in probes])
        preg = np.array([p["region"] for p in probes])
        maps = {}
        for variant, v in vs.items():
            if variant == "normal":
                continue
            gain = v - vs["normal"]
            maps[variant] = gain
            if variant in ["spatial", "temporal"]:
                gv = gain.ravel()[pids]
                nv = vs["normal"].ravel()[pids]
                for name in np.unique(preg):
                    m = preg == name
                    rows.append(dict(id=id_, source=variant, region=name, n=int(m.sum()), normal_V=float(nv[m].mean()), gain=float(gv[m].mean()), positive_fraction=float((gv[m] > 0).mean())))
            else:
                for name in ["all"] + list(np.unique(reg)):
                    m = np.ones(shape, dtype=bool) if name == "all" else reg == name
                    rows.append(
                        dict(id=id_, source=variant, region=name, n=int(m.sum()), normal_V=float(vs["normal"][m].mean()), gain=float(gain[m].mean()), positive_fraction=float((gain[m] > 0).mean()))
                    )
        np.savez_compressed(out / f"{id_}_context_gain.npz", normal=vs["normal"], **maps, probe_indices=pids, probe_regions=preg)
        allmaps[id_] = maps
    (out / "context_gain.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
    with (out / "context_gain.csv").open("w") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    for row in rows:
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
