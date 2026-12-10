"""Paired Monte Carlo branch bootstrap; fixed prompt, dense state and intervention noise."""

import json
from pathlib import Path

import numpy as np
import torch
from analyze_uncertainty import regions

WORK = Path(__file__).resolve().parent


def main():
    torch.set_num_threads(8)
    torch.set_grad_enabled(False)
    rng = np.random.default_rng(73191)
    counts = np.stack([np.bincount(rng.integers(0, 8, 8), minlength=8) for _ in range(10000)]).astype(np.float64)

    def boot(gram):
        return ((counts * np.diag(gram)).sum(1) - np.einsum("bi,ij,bj->b", counts, gram, counts) / 8) / 7

    rows = []
    for id_ in ["T04_TEXT", "I02_FACE", "F01_CLAP"]:
        folder = WORK / id_ / "interventions"
        g = json.loads((WORK / id_ / "geometry.json").read_text())
        shape = (g["num_latent_frames"], g["latent_height"] // 2, g["latent_width"] // 2)
        reg = regions(id_, shape).ravel()
        final = torch.load(WORK / id_ / "dense_drafts.pt", map_location="cpu", weights_only=True)["snapshots"][-1]["video"][g["num_condition_video_rows"] :].double()
        den = float(final.norm(dim=1).median().square())
        del final
        probes = json.loads((folder / "probes.json").read_text())
        pids = np.array([p["index"] for p in probes])
        preg = np.array([p["region"] for p in probes])
        early = np.load(WORK / "analysis" / f"{id_}_uncertainty.npz")["d34"].ravel() < 4
        groups = {"all": np.ones(len(reg), dtype=bool), **{r: reg == r for r in np.unique(reg)}, "early": early, "late": ~early}
        normal = torch.stack([torch.load(folder / f"normal_b{b}.pt", map_location="cpu", weights_only=True)["video"][g["num_condition_video_rows"] :].double() for b in range(8)])
        for variant in ["audio", "reference", "spatial", "temporal"]:
            if not (folder / f"{variant}_b7.pt").exists():
                continue
            data = []
            for b in range(8):
                d = torch.load(folder / f"{variant}_b{b}.pt", map_location="cpu", weights_only=True)
                data.append(d["video"][d["num_condition_video_rows"] :].double())
            x = torch.stack(data)
            del data, d
            use = groups if variant in ["audio", "reference"] else {r: pids[preg == r] for r in np.unique(preg)}
            for region, mask in use.items():
                nx = normal[:, mask].flatten(1)
                vx = x[:, mask].flatten(1)
                n_tokens = normal[:, mask].shape[1]
                ng = (nx @ nx.T).numpy() / n_tokens / den
                vg = (vx @ vx.T).numpy() / n_tokens / den
                samples = boot(vg) - boot(ng)
                delta = float((np.trace(vg) - vg.sum() / 8) / 7 - (np.trace(ng) - ng.sum() / 8) / 7)
                row = dict(
                    id=id_,
                    source=variant,
                    region=region,
                    gain=delta,
                    ci95=(2 * delta - np.quantile(samples, [0.975, 0.025])).tolist(),
                    n_tokens=n_tokens,
                    bootstrap_repeats=10000,
                    unit="paired future-noise branch; 8 branches, fixed prompt and intervention noise; basic bootstrap interval",
                )
                rows.append(row)
                print(row, flush=True)
            del x
        del normal
    (WORK / "analysis/context_bootstrap.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
