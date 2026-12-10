"""C0 own/context residual candidates and actual guided draft on identical held-out native-U."""

import numpy as np
import torch
from candidates import P_CTX, P_OWN, correspondence, predict, raw_features, ring
from common import SEEDS, SPLITS, WORK, csv_rows, region_masks


def main():
    torch.set_num_threads(8)
    models = {k: torch.load(WORK / f"models_k{k}.pt", weights_only=False) for k in [2, 3]}
    rows = []
    ci = []
    for scene in SPLITS["test"]:
        for seed in SEEDS:
            tr = torch.load(WORK / "trajectories" / scene / f"seed_{seed}/trajectory.pt", weights_only=True)
            shape = (tr["geometry"]["num_latent_frames"], 24, 42)
            target = tr["drafts"][3]
            root = WORK / "closed/point1" / scene / f"seed_{seed}"
            base = torch.load(root / "freeze_measured0/records.pt", weights_only=True)
            guide = torch.load(root / "guide_measured0/records.pt", weights_only=True)
            history = []
            for index, rec in enumerate(base):
                history.append(rec["draft"])
                k = index + 1
                if k not in [2, 3]:
                    continue
                U = ~base[k - 2]["committed"]
                d = rec["draft"]
                scale = d.norm(dim=1).median().square() / 96
                values = dict(
                    C0=d,
                    C1=d + predict(raw_features(history, k, tr["condition"], shape, "A3"), models[k]["A3"]),
                    C2=d + predict(raw_features(history, k, tr["condition"], shape, "A4"), models[k]["A4"]),
                    C2_shifted=d + predict(raw_features(history, k, tr["condition"], shape, "A5"), models[k]["A5"]),
                )
                # Negative control shifts all contextual correspondence while preserving identical own features/head.
                prev = d - history[k - 2] if k > 1 else torch.zeros_like(d)
                older = history[k - 2] - history[k - 3] if k > 2 else torch.zeros_like(d)
                own = torch.cat([d, prev, older, d.new_full((len(d), 1), [1.0, 0.947368443, 0.857142866][k - 1]), d.new_full((len(d), 1), float(k))], 1) @ P_OWN
                ref = correspondence(d, tr["condition"], shape)["reference"] if len(tr["condition"]) else torch.zeros_like(d)
                neighbor = ring(d, shape).reshape(shape[0], 1008, 96).roll(379, 1).reshape(-1, 96)
                reference = ref.reshape(shape[0], 1008, 96).roll(379, 1).reshape(-1, 96)
                ctx = torch.cat([neighbor - d, reference - d if len(tr["condition"]) else torch.zeros_like(d)], 1) @ P_CTX
                values["C2_all_context_shifted"] = d + predict(torch.cat([own, ctx], 1), models[k]["A4"])
                if k == 3:
                    values["C3"] = guide[2]["draft"]
                for region, mask in region_masks(scene, shape).items():
                    m = U & torch.from_numpy(mask)
                    if not m.any():
                        continue
                    errors = {method: (value - target).square().mean(1) / scale for method, value in values.items()}
                    for method, error in errors.items():
                        rows.append(
                            dict(
                                scene=scene,
                                seed=seed,
                                k=k,
                                region=region,
                                method=method,
                                U_tokens=int(m.sum()),
                                normalized_mse=float(error[m].mean()),
                                relative_gain_vs_C0=float(1 - error[m].mean() / errors["C0"][m].mean()),
                                same_S_for_C3=torch.equal(base[1]["committed"], guide[1]["committed"]) if k == 3 else True,
                                classification="held-out same-U candidate evaluation; C3 real guided forward, C1/C2 offline visible predictor",
                            )
                        )
                    # contiguous latent-frame bootstrap, not random adjacent token split.
                    frame = torch.arange(len(d)) // 1008
                    count = torch.bincount(frame, weights=m.float(), minlength=shape[0]).numpy()
                    rng = np.random.default_rng(20261202)
                    draws = rng.integers(0, shape[0], (1000, shape[0]))
                    valid = count[draws].sum(1) > 0
                    for candidate, reference in [("C1", "C0"), ("C2", "C1"), ("C2_shifted", "C2")]:
                        a = torch.bincount(frame, weights=errors[reference] * m, minlength=shape[0]).numpy()
                        b = torch.bincount(frame, weights=errors[candidate] * m, minlength=shape[0]).numpy()
                        gain = 1 - b[draws].sum(1)[valid] / a[draws].sum(1)[valid]
                        ci.append(
                            dict(
                                scene=scene,
                                seed=seed,
                                k=k,
                                region=region,
                                comparison=candidate + "_vs_" + reference,
                                gain=float(1 - errors[candidate][m].mean() / errors[reference][m].mean()),
                                ci_low=float(np.quantile(gain, 0.025)),
                                ci_high=float(np.quantile(gain, 0.975)),
                                resampling="1000 latent-frame paired bootstraps; within-video only",
                            )
                        )
    csv_rows(WORK / "heldout_mechanism_comparison.csv", rows)
    csv_rows(WORK / "heldout_predictor_intervals.csv", ci)
    print("HELDOUT_MECHANISM_DONE", len(rows), len(ci), flush=True)


if __name__ == "__main__":
    main()
