"""Aggregate quality, oracle labels and held-out predictor evidence without speed claims."""

import json

import numpy as np
from common import ROI, SCENES, WORK, csv_rows, write


def main():
    quality = [json.loads(p.read_text()) for p in (WORK / "jobs").glob("*/*/quality.json")]
    lookup = {(r["scene"], r["tag"]): r for r in quality}
    latent = json.loads((WORK / "replay_latent.json").read_text())
    if (WORK / "head_replay_latent.json").exists():
        latent += json.loads((WORK / "head_replay_latent.json").read_text())
    rows = []
    local = []
    for q in quality:
        if q["phase"] not in ["submission", "replay"]:
            continue
        scene = q["scene"]
        base = lookup[(scene, "dense")]
        out = {k: q[k] for k in ["scene", "tag", "classification", "phase"]}
        out.update(
            {
                k: q.get(k)
                for k in [
                    "method",
                    "predictor",
                    "k",
                    "selection",
                    "target_budget",
                    "actual_fraction",
                    "selected_tokens",
                ]
            }
        )
        for key in [
            "musiq_full",
            "musiq_local",
            "laplacian_full",
            "laplacian_local",
            "pixel_L1_full",
            "pixel_L2_full",
            "pixel_L1_local",
            "pixel_L2_local",
            "laplacian_error_full",
            "laplacian_error_local",
            "selected_pixel_L1",
            "selected_pixel_L2",
        ]:
            out[key] = q.get(key)
        for key in ["musiq_full", "musiq_local", "laplacian_full", "laplacian_local"]:
            out[key + "_delta_dense"] = q[key] - base[key]
        if q["phase"] == "replay":
            b = int(q["target_budget"] * 100)
            direct = lookup.get((scene, f"replay_{b}_B_R_direct"))
            if direct:
                for key in [
                    "musiq_full",
                    "musiq_local",
                    "laplacian_full",
                    "laplacian_local",
                ]:
                    out[key + "_delta_Rdirect"] = q[key] - direct[key]
            for region in ["all", ROI[scene][0], "background"]:
                matches = [r for r in latent if (r["scene"], r["method"], r["target_budget"], r["region"]) == (scene, q["method"], q["target_budget"], region)]
                if matches:
                    out["latent_error_" + region] = matches[0]["latent_error"]
        rows.append(out)
        local.append(out)
    write(WORK / "quality_all.json", quality)
    csv_rows(WORK / "quality_all.csv", quality)
    replay = [r for r in rows if r["phase"] == "replay"]
    write(WORK / "replay_results.json", replay)
    csv_rows(WORK / "replay_results.csv", replay)
    write(WORK / "local_quality_table.json", local)
    csv_rows(WORK / "local_quality_table.csv", local)
    sigmas = {}
    for scene in SCENES:
        dense = [lookup.get((scene, t)) for t in ["dense", "dense_seed1", "dense_seed2"]]
        if all(dense):
            sigmas[scene] = {
                key: float(np.std([d[key] for d in dense], ddof=1))
                for key in [
                    "musiq_full",
                    "musiq_local",
                    "laplacian_full",
                    "laplacian_local",
                ]
            }
    if len(sigmas) == 3:
        write(
            WORK / "seed_sigma.json",
            {
                "definition": "archived dense seeds0/1/2 redecoded in this experiment;sampleddof1",
                "values": sigmas,
            },
        )
    print("REPORT_TABLES", len(quality), "quality,", len(replay), "replay", flush=True)


if __name__ == "__main__":
    main()
