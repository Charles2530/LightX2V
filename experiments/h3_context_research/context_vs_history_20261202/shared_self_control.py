"""Additional exact-own-information capacity control, LOSO and same train budget."""

import numpy as np
import torch
from common import SCENES, WORK, csv_rows, region_masks, write
from features import fit, predict
from offline import data

torch.set_num_threads(4)
g = torch.Generator().manual_seed(2302)
p = torch.randn(96, 48, generator=g) / 96**0.5
rows = []
comparisons = []
for test in SCENES:
    for k in [2, 3]:
        trainx = []
        trainy = []
        for train in SCENES:
            if train == test:
                continue
            d, x, y, t, m = data(train, k, "B")
            shared = x[:, :96]
            xx = torch.cat([shared, shared @ p], 1)
            eligible = m["remaining"][k].nonzero().flatten()
            ids = eligible[torch.linspace(0, len(eligible) - 1, 12000).long()]
            trainx.append(xx[ids])
            trainy.append(y[ids])
        model = fit(torch.cat(trainx), torch.cat(trainy), 0.1)
        d, x, y, t, m = data(test, k, "B")
        shared = x[:, :96]
        pred = d[k - 1] + predict(torch.cat([shared, shared @ p], 1), model)
        model.update(
            extra_projection=p,
            fit_videos=[s for s in SCENES if s != test],
            test_video=test,
            own_information="identical first96 shared dimensions as C; extra48 fixed redundant transform, no additional own information",
            alpha=0.1,
            sample_count=24000,
            parameters=13920,
        )
        dest = WORK / "checkpoints" / test
        torch.save(model, dest / f"B_shared_k{k}.pt")
        np.save(WORK / "data" / test / f"prediction_B_shared_k{k}.npy", pred.numpy())
        den = float(t["den"])
        halves = torch.from_numpy(t["halves"])
        hv = torch.from_numpy(t["half_var"])
        risk = ((pred - halves[0]).square().sum(1) + (pred - halves[1]).square().sum(1) + hv[0] + hv[1]) / (2 * den)
        meanerr = (pred - torch.from_numpy(t["mu"])).square().sum(1) / den
        denseerr = (pred - d[3]).square().sum(1) / den
        remain = m["remaining"][k].numpy()
        regions = region_masks(test, (len(x) // 1008, 24, 42))
        reference = dict(np.load(WORK / "data" / test / f"errors_k{k}.npz"))
        for region, mask in regions.items():
            mask = mask & remain
            if not mask.any():
                continue
            own = float(risk[mask].mean())
            ctx = float(reference["C"][mask].mean())
            direct = float(reference["A"][mask].mean())
            row = {
                "scene": test,
                "k": k,
                "region": region,
                "tokens": int(mask.sum()),
                "A_branch_risk": direct,
                "B_shared_branch_risk": own,
                "C_branch_risk": ctx,
                "C_vs_B_shared_gain": 1 - ctx / own,
                "B_shared_vs_A_gain": 1 - own / direct,
                "B_shared_target_mean_squaredL2": float(meanerr[mask].mean()),
                "B_shared_dense_squaredL2": float(denseerr[mask].mean()),
                "effective_df": model["effective_df"],
                "classification": "dense oracle analysis; equal shared own information; equal parameter/training budgets",
            }
            rows.append(row)
            print("SHARED_CONTROL", row, flush=True)
        # Same-mask replay visualizes this B together with the original control.
        from common import SOURCE

        dense = torch.load(SOURCE / test / "dense_drafts.pt", weights_only=True, map_location="cpu")
        cv = dense["geometry"]["num_condition_video_rows"]
        selected = np.load(WORK / "data" / test / f"matched_mask_k{k}.npy")
        folder = WORK / "jobs" / test / f"replay_k{k}_B_shared"
        folder.mkdir(parents=True, exist_ok=True)
        video = dense["snapshots"][3]["video"].clone()
        video[cv:][selected] = pred[selected]
        torch.save({"video": video, "audio": dense["snapshots"][3]["audio"]}, folder / "latents.pt")
        torch.save({"frozen": torch.from_numpy(selected)}, folder / "replay_state.pt")
        write(
            folder / "job.json",
            {
                "scene": test,
                "method": "B_shared",
                "phase": "replay",
                "classification": "oracle replay",
                "k": k,
                "fraction": float(selected.mean()),
                "own_information": "identical to C shared96; redundant extra48",
            },
        )
        csv_rows(WORK / "shared_self_control.csv", rows)
