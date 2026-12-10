"""Common online control masks from baseline's causally visible states, never future labels."""

import math

import torch
from common import SCENES, SOURCE, WORK, write

rows = []
for scene in SCENES:
    path = WORK / "online" / scene / "freeze_measured0/records.pt"
    if not path.exists():
        continue
    records = torch.load(path, weights_only=True)
    dense = torch.load(SOURCE / scene / "dense_drafts.pt", weights_only=True, map_location="cpu")
    cv = dense["geometry"]["num_condition_video_rows"]
    previous = dense["snapshots"][0]["video"][cv:]
    n = len(previous)
    committed = torch.zeros(n, dtype=torch.bool)
    extra = torch.zeros(n, dtype=torch.bool)
    out = {"native": {}, "extra": {}}
    for record in records:
        k = record["k"]
        score = (record["draft"] - previous).norm(dim=1)
        eligible = record["native_new"] & ~(committed | extra)
        ids = eligible.nonzero().flatten()
        active_count = int((~(committed | extra)).sum())
        count = max(0, active_count - min(math.ceil((active_count - len(ids)) / 1024) * 1024, active_count))
        native = torch.zeros(n, dtype=torch.bool)
        native[ids[score[ids].argsort(stable=True)[:count]]] = True
        out["native"][k] = native
        active = ~(committed | native | extra)
        ids = active.nonzero().flatten()
        ids = ids[score[ids].argsort(stable=True)]
        # At most5% full video new extra at each decision; same exact IDs for A/B/C.
        active_count = int(active.sum())
        desired = min(len(ids), int(0.05 * n))
        count = max(0, active_count - min(math.ceil((active_count - desired) / 1024) * 1024, active_count))
        selected = torch.zeros(n, dtype=torch.bool)
        selected[ids[:count]] = True
        out["extra"][k] = selected
        committed |= native
        extra |= selected
        previous = record["draft"]
    outdir = WORK / "fixed_masks"
    outdir.mkdir(exist_ok=True)
    torch.save(out, outdir / f"{scene}.pt")
    rows.append(
        {
            "scene": scene,
            "native": {k: int(v.sum()) for k, v in out["native"].items()},
            "extra": {k: int(v.sum()) for k, v in out["extra"].items()},
            "classification": "controlled real inference; common baseline-derived causal mask; not adaptive deployment",
        }
    )
write(WORK / "fixed_masks/manifest.json", rows)
