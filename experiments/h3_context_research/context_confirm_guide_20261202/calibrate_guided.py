"""Calibrate actual guided-state verifier precision using calibration prompts only."""

import json

import torch
from candidates import correspondence, predict, verifier_features
from common import SPLITS, WORK, write


def main():
    torch.set_num_threads(8)
    params = json.loads((WORK / "screened_parameters.json").read_text())
    vm = torch.load(WORK / "verifiers.pt", weights_only=False)[3]["A0"]
    scores = []
    errors = []
    key = f"{params['guide_group']}_beta{params['guide_beta']}_B1"
    for scene in SPLITS["calibration"]:
        for seed in [0, 1]:
            p = torch.load(WORK / "pilot" / scene / f"native_seed{seed}" / "paired.pt", weights_only=True)
            tr = torch.load(WORK / "trajectories" / scene / f"seed_{seed}/trajectory.pt", weights_only=True)
            ids = p["active_ids"]
            d = p["committed_rows"].float().clone()
            d[ids] = p.get(key, p["base"])
            scale = d.norm(dim=1).median().square() / 96
            match = correspondence(d, tr["condition"], p["grid"])
            vf = verifier_features(d, tr["drafts"][1], d, match, scale)
            scores.append(predict(vf, vm).flatten()[ids])
            errors.append((d[ids] - tr["drafts"][3][ids]).square().mean(1) / scale)
    score = torch.cat(scores)
    err = torch.cat(errors)
    order = score.argsort(stable=True)
    cuts = []
    stats = []
    for tol in params["tolerances"]["3"]:
        good = err <= tol
        precision = good[order].float().cumsum(0) / torch.arange(1, len(order) + 1)
        valid = ((precision >= 0.95) & (torch.arange(len(order)) >= 255)).nonzero().flatten()
        cut = float(score[order[valid[-1]]]) if len(valid) else -1e9
        selected = score <= cut
        cuts.append(cut)
        stats.append(
            dict(tolerance=tol, threshold=cut, coverage=float(selected.float().mean()), accepted=int(selected.sum()), precision=float(good[selected].float().mean()) if selected.any() else None)
        )
    params["guided_verifier_thresholds"] = cuts
    params["guided_verifier_calibration"] = stats
    write(WORK / "screened_parameters.json", params)
    write(WORK / "guided_verifier_calibration.json", stats)
    print("GUIDED_CALIBRATED", stats, flush=True)


if __name__ == "__main__":
    main()
