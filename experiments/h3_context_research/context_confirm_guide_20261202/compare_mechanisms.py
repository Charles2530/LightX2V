"""Residual prediction vsactual guided forward onidentical activeU, evaluation labels only."""

import json

import torch
from candidates import predict, raw_features
from common import WORK, csv_rows, region_masks


def main():
    torch.set_num_threads(8)
    rows = []
    models = torch.load(WORK / "models_k3.pt", weights_only=False)
    for path in (WORK / "pilot").glob("*/*/paired.pt"):
        scene = path.parent.parent.name
        source = path.parent.name
        pair = torch.load(path, weights_only=True)
        base = pair["base"]
        target = pair["target"]
        ids = pair["active_ids"]
        tr = torch.load(WORK / "trajectories" / scene / f"seed_{pair.get('seed', 0)}/trajectory.pt", weights_only=True)
        history = [tr["drafts"][0], tr["drafts"][1], tr["drafts"][2].clone()]
        history[-1][ids] = base
        # Nonactive rows usevisiblecommits; nofuture d3ofS ascontext.
        history[-1][pair["frozen"]] = pair.get("committed_rows", tr["drafts"][1])[pair["frozen"]]
        results = {"C0": base}
        for name, model in [("C1", models["A3"]), ("C2", models["A4"])]:
            results[name] = base + predict(raw_features(history, 3, tr["condition"], pair["grid"], name), model)[ids]
        params = json.loads((WORK / "frozen_parameters.json").read_text()) if (WORK / "frozen_parameters.json").exists() else None
        if params and params["guide_beta"]:
            group = {0: "early", 24: "middle", 48: "late"}[params["guide_layers"][0]]
            key = f"{group}_beta{params['guide_beta']}_B1"
            results["C3"] = pair.get(key, base)
        else:
            results["C3"] = base
        scale = base.norm(dim=1).median().square() / 96
        for name, value in results.items():
            err = (value - target).square().mean(1) / scale
            for region, mask in region_masks(scene, pair["grid"]).items():
                m = torch.from_numpy(mask)[ids]
                if m.any():
                    rows.append(
                        {
                            "scene": scene,
                            "source": source,
                            "seed": pair.get("seed", 0),
                            "method": name,
                            "region": region,
                            "U_tokens": int(m.sum()),
                            "normalized_error": float(err[m].mean()),
                            "label": "normal4stepfinal",
                            "classification": "paired mechanism screen, training prompts only",
                            "C3_fallback": bool(params and params["guide_is_fallback"]),
                        }
                    )
    csv_rows(WORK / "mechanism_comparison.csv", rows)


if __name__ == "__main__":
    main()
