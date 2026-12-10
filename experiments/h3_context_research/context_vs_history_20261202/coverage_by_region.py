"""Actual native/extra commits per fixed region; no duplicate token-step savings."""

import numpy as np
import torch
from common import SCENES, WORK, csv_rows, region_masks

rows = []
for scene in SCENES:
    shape = (len(np.load(WORK / "data" / scene / "drafts_raw.npy", mmap_mode="r")[0]) // 1008, 24, 42)
    masks = region_masks(scene, shape)
    baseline = torch.load(WORK / "online" / scene / "freeze_measured0/freeze_at.pt", weights_only=True)
    for method in ["freeze", "B", "C", "A_matched", "B_matched", "C_matched"]:
        p = WORK / "online" / scene / f"{method}_measured0"
        records = torch.load(p / "records.pt", weights_only=True)
        actual = torch.load(p / "freeze_at.pt", weights_only=True)
        for r in records:
            for region, mask in masks.items():
                m = torch.from_numpy(mask)
                diff = (baseline - actual).clamp_min(0)
                extra = r["extra_new"] & m
                rows.append(
                    {
                        "scene": scene,
                        "method": method,
                        "k": r["k"],
                        "region": region,
                        "region_tokens": int(m.sum()),
                        "native_new": int((r["native_new"] & m).sum()),
                        "extra_new": int(extra.sum()),
                        "extra_fraction_region": float(extra.sum() / m.sum()),
                        "extra_fraction_full": float(extra.float().mean()),
                        "net_earlier_token_steps": int(diff[extra].sum()),
                        "saves_one_forward": int(((diff == 1) & extra).sum()),
                        "saves_two_forwards": int(((diff == 2) & extra).sum()),
                        "classification": "real inference" if "matched" not in method else "controlled real inference; exact common mask",
                    }
                )
csv_rows(WORK / "commit_coverage_by_region.csv", rows)
