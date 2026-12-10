"""Whole-latent-frame paired bootstrap on fixedS/U diagnostics; not token-iid significance."""

import json

import numpy as np
import torch
from common import WORK, csv_rows, region_masks


def main():
    torch.set_num_threads(4)
    params = json.loads((WORK / "frozen_parameters.json").read_text())
    key = f"{params['guide_group']}_beta{params['guide_beta']}_B1"
    rng = np.random.default_rng(20261202)
    rows = []
    for path in (WORK / "pilot").glob("*/*/paired.pt"):
        scene = path.parent.parent.name
        source = path.parent.name
        t = torch.load(path, weights_only=True)
        ids = t["active_ids"]
        shape = t["grid"]
        base = t["base"]
        target = t["target"]
        value = t.get(key, base)
        scale = base.norm(dim=1).median().square() / 96
        e0 = ((base - target).square().mean(1) / scale).numpy()
        e1 = ((value - target).square().mean(1) / scale).numpy()
        frame = ids.numpy() // (shape[1] * shape[2])
        frames = np.arange(shape[0])
        draws = rng.integers(0, len(frames), (1000, len(frames)))
        tol = params["tolerances"]["3"][1]
        for region, mask in region_masks(scene, shape).items():
            m = mask[ids.numpy()]
            counts = np.bincount(frame, weights=m, minlength=len(frames))
            a = np.bincount(frame, weights=e0 * m, minlength=len(frames))
            b = np.bincount(frame, weights=e1 * m, minlength=len(frames))
            net = np.bincount(frame, weights=(((e0 > tol) & (e1 <= tol)).astype(int) - ((e0 <= tol) & (e1 > tol)).astype(int)) * m, minlength=len(frames))
            valid = counts[draws].sum(1) > 0
            gain = 1 - b[draws].sum(1)[valid] / a[draws].sum(1)[valid]
            coverage = net[draws].sum(1) / int(np.prod(shape))
            if not m.any():
                continue
            rows.append(
                dict(
                    scene=scene,
                    source=source,
                    region=region,
                    U_tokens=int(m.sum()),
                    error_gain=float(1 - e1[m].mean() / e0[m].mean()),
                    error_gain_ci_low=float(np.quantile(gain, 0.025)),
                    error_gain_ci_high=float(np.quantile(gain, 0.975)),
                    net_full=float(net.sum() / np.prod(shape)),
                    net_full_ci_low=float(np.quantile(coverage, 0.025)),
                    net_full_ci_high=float(np.quantile(coverage, 0.975)),
                    bootstrap="1000 whole latent-frame resamples within one video; not prompt-generalization",
                    classification="training/calibration paired diagnostic; oracle sources explicitly labeled",
                )
            )
    csv_rows(WORK / "paired_guidance_intervals.csv", rows)
    print("PAIRED_INTERVALS", len(rows), flush=True)


if __name__ == "__main__":
    main()
