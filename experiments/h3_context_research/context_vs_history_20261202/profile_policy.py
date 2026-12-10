"""CUDA-event feature/predict/verify decomposition; not an end-to-end speed estimate."""

import sys

import torch
from common import ROOT, SCENES, SOURCE, WORK, csv_rows

sys.path.insert(0, str(ROOT))
from features import features, predict, risk_features
from online_scheduler import device_model


def main():
    torch.set_grad_enabled(False)
    torch.set_num_threads(8)
    projections = device_model(torch.load(WORK / "projections.pt", weights_only=True), "cuda")
    rows = []
    for scene in SCENES:
        dense = torch.load(SOURCE / scene / "dense_drafts.pt", weights_only=True, map_location="cpu")
        cv = dense["geometry"]["num_condition_video_rows"]
        records = torch.load(WORK / "online" / scene / "freeze_measured0/records.pt", weights_only=True)
        history = [dense["snapshots"][0]["video"][cv:].to("cuda")]
        condition = dense["snapshots"][0]["video"][:cv].to("cuda")
        shape = (len(history[0]) // 1008, 24, 42)
        for record in records:
            k = record["k"]
            history.append(record["draft"].to("cuda"))
            sigma = dense["snapshots"][k - 1]["sigma_video"]
            for method in ["B", "C"]:
                model = device_model(torch.load(WORK / "checkpoints" / scene / f"{method}_k{k}.pt", weights_only=False, map_location="cpu"), "cuda")
                measurements = []
                for rep in range(55):
                    e = [torch.cuda.Event(enable_timing=True) for _ in range(4)]
                    e[0].record()
                    x = features(history, k, shape, condition, sigma, method, projections)
                    e[1].record()
                    delta = predict(x, model)
                    e[2].record()
                    risk = predict(risk_features(history[-1], history[-2], delta), model["risk_model"]).flatten()
                    _ = risk <= model["calibration"]["score_threshold"]
                    e[3].record()
                    e[3].synchronize()
                    if rep >= 5:
                        measurements.append([e[i].elapsed_time(e[i + 1]) for i in range(3)])
                val = torch.tensor(measurements)
                row = {
                    "scene": scene,
                    "k": k,
                    "method": method,
                    "features_ms": float(val[:, 0].mean()),
                    "linear_head_ms": float(val[:, 1].mean()),
                    "risk_validation_ms": float(val[:, 2].mean()),
                    "total_gpu_ms": float(val.sum(1).mean()),
                    "total_gpu_std_ms": float(val.sum(1).std()),
                    "repeats": 50,
                    "classification": "policy-only microprofile; baseline visible history; not request speedup",
                    "note": "common feature implementation computes unused neighbor summary in B as well; only own projected features enter B; model parameter and sample budget matched",
                }
                rows.append(row)
                print("POLICY_PROFILE", row, flush=True)
                csv_rows(WORK / "policy_profile.csv", rows)


if __name__ == "__main__":
    main()
