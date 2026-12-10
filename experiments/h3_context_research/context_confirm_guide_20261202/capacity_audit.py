"""Audit linear feature rank/effective ridge degrees of freedom; no fitting or parameter selection."""

import torch
from candidates import raw_features
from common import SEEDS, SPLITS, WORK, csv_rows


def main():
    torch.set_num_threads(4)
    rows = []
    for k in [1, 2, 3]:
        model = torch.load(WORK / f"models_k{k}.pt", weights_only=False)
        grams = {m: torch.zeros(96, 96, dtype=torch.float64) for m in ["A3", "A4"]}
        n = 0
        for scene in SPLITS["train"]:
            for seed in SEEDS:
                tr = torch.load(WORK / "trajectories" / scene / f"seed_{seed}/trajectory.pt", weights_only=True)
                shape = (tr["geometry"]["num_latent_frames"], 24, 42)
                ids = torch.linspace(0, len(tr["drafts"][0]) - 1, 6000).long()
                for method in ["A3", "A4"]:
                    x = raw_features(tr["drafts"][:k], k, tr["condition"], shape, method)[ids].double()
                    vm = model[method]
                    x = (x - vm["mean"].double()) / vm["std"].double()
                    grams[method] += x.T @ x
                n += len(ids)
        for method, gram in grams.items():
            eig = torch.linalg.eigvalsh(gram).clamp_min(0)
            rank = int((eig > eig.max() * 1e-6).sum())
            df = float((eig / (eig + 0.1 * n)).sum())
            rows.append(
                dict(
                    k=k,
                    method=method,
                    parameters=model[method]["parameters"],
                    training_tokens=n,
                    numerical_feature_rank=rank,
                    ridge_effective_df=df,
                    matching="parameter-count and sample-budget matched; own extra features are redundant, effective rank not matched",
                    classification="posthoc model-capacity audit only; models unchanged",
                )
            )
    csv_rows(WORK / "capacity_audit.csv", rows)
    print("CAPACITY_AUDITED", rows, flush=True)


if __name__ == "__main__":
    main()
