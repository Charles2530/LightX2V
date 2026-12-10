"""Small residual heads; entire videos are disjoint across train/validation/test."""

import copy
import json
import time

import numpy as np
import torch
from common import WORK, csv_rows, quadrants, write
from head_features import features
from torch import nn
from torch.nn import functional as F


class ResidualHead(nn.Module):
    def __init__(self, dimension):
        super().__init__()
        self.net = nn.Sequential(
            nn.LayerNorm(dimension),
            nn.Linear(dimension, 128),
            nn.SiLU(),
            nn.Linear(128, 96),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x)


def batch_features(scene, version, control=None):
    return np.concatenate([features(scene, k, version, control) for k in [1, 2, 3]])


def target(scene):
    folder = WORK / "data" / scene
    drafts = np.load(folder / "drafts_raw.npy")
    return np.concatenate([np.load(folder / f"k{k}.npz")["mean"] - drafts[k - 1] for k in [1, 2, 3]])


def predict(model, x, mean, std, yscale, device):
    output = []
    with torch.no_grad():
        for start in range(0, len(x), 4096):
            xb = torch.from_numpy((x[start : start + 4096] - mean) / std).to(device)
            output.append((model(xb) * yscale).cpu().numpy())
    return np.concatenate(output)


def main():
    assert torch.cuda.is_available()
    torch.set_num_threads(8)
    torch.manual_seed(22017)
    torch.backends.cuda.matmul.allow_tf32 = False
    splits = json.loads((WORK / "splits.json").read_text())
    metrics = []
    curves = json.loads((WORK / "training_history.json").read_text()) if (WORK / "training_history.json").exists() else []
    checkpoints = WORK / "predictor_checkpoints"
    checkpoints.mkdir(exist_ok=True)
    for fold in splits:
        train, validation, test = (
            fold["train"][0],
            fold["validation"][0],
            fold["test"][0],
        )
        for version in [1, 2]:
            dest = checkpoints / f"test_{test}_v{version}.pt"
            rng = np.random.default_rng(22017)
            x = batch_features(train, version)
            y = target(train)
            count = len(x) // 3
            ids = np.concatenate([rng.choice(count, min(count, 21846), replace=False) + k * count for k in range(3)])
            x = x[ids]
            y = y[ids]
            mean = x.mean(0)
            std = np.maximum(x.std(0), 1e-3)
            scale = np.maximum(y.std(0), 1e-3).astype(np.float32)
            xv = batch_features(validation, version)
            yv = target(validation)
            vids = rng.choice(len(xv), min(len(xv), 12288), replace=False)
            xt = torch.from_numpy((x - mean) / std).cuda()
            yt = torch.from_numpy(y / scale).cuda()
            vx = torch.from_numpy((xv[vids] - mean) / std).cuda()
            vy = torch.from_numpy(yv[vids] / scale).cuda()
            yscale = torch.from_numpy(scale).cuda()
            torch.manual_seed(22017)
            model = ResidualHead(x.shape[1]).cuda()
            optimizer = torch.optim.AdamW(model.parameters(), lr=0.001, weight_decay=0.001)
            best = float("inf")
            best_state = None
            bad = 0
            started = time.perf_counter()
            if dest.exists():
                existing = torch.load(dest, map_location="cpu", weights_only=True)
                model.load_state_dict(existing["model"])
                best_state = copy.deepcopy(existing["model"])
                epochs = existing["epochs"]
                duration = existing["train_seconds"]
            else:
                curves = [r for r in curves if (r["test"], r["version"]) != (test, version)]
                for epoch in range(40):
                    model.train()
                    order = torch.randperm(len(xt), device="cuda")
                    losses = []
                    for batch in order.split(2048):
                        loss = F.smooth_l1_loss(model(xt[batch]), yt[batch])
                        optimizer.zero_grad()
                        loss.backward()
                        optimizer.step()
                        losses.append(float(loss.detach()))
                    model.eval()
                    with torch.no_grad():
                        vloss = float(F.smooth_l1_loss(model(vx), vy))
                    curves.append(
                        {
                            "test": test,
                            "version": version,
                            "epoch": epoch + 1,
                            "train_loss": float(np.mean(losses)),
                            "validation_loss": vloss,
                        }
                    )
                    if vloss < best - 1e-5:
                        best = vloss
                        best_state = copy.deepcopy(model.state_dict())
                        bad = 0
                    else:
                        bad += 1
                    if bad >= 6:
                        break
                epochs = epoch + 1
                torch.cuda.synchronize()
                duration = time.perf_counter() - started
                model.load_state_dict(best_state)
                torch.save(
                    {
                        "model": {k: v.cpu() for k, v in best_state.items()},
                        "dimension": x.shape[1],
                        "feature_mean": torch.from_numpy(mean),
                        "feature_std": torch.from_numpy(std),
                        "residual_scale": torch.from_numpy(scale),
                        "train": train,
                        "validation": validation,
                        "test": test,
                        "epochs": epochs,
                        "train_seconds": duration,
                        "hidden_projection": "features/hidden_projection.pt",
                        "seed": 22017,
                        "training_tokens": len(ids),
                        "loss": "channel-standardized residual SmoothL1",
                    },
                    dest,
                )
            model.eval()
            folder = WORK / "data" / test
            drafts = np.load(folder / "drafts_raw.npy")
            regions = dict(np.load(folder / "regions.npz"))
            n = drafts.shape[1]
            for control in [None] if version == 1 else [None, "shuffled", "random", "wrongtime"]:
                testx = batch_features(test, version, control)
                start = time.perf_counter()
                delta = predict(model, testx, mean, std, yscale, "cuda")
                torch.cuda.synchronize()
                elapsed = time.perf_counter() - start
                tag = f"head_v{version}" + ("" if control is None else "_" + control)
                for k in [1, 2, 3]:
                    predicted = delta[(k - 1) * n : k * n]
                    z = drafts[k - 1] + predicted
                    np.savez_compressed(
                        folder / f"predictors_k{k}" / f"{tag}.npz",
                        z=z,
                        correction=predicted,
                    )
                    d = dict(np.load(folder / f"k{k}.npz"))
                    den = float(d["denominator"])
                    truth = d["mean"] - drafts[k - 1]
                    masks = {
                        "all": regions["all"],
                        **regions,
                        "quadrant": quadrants(d["S"], d["V"], True)["S_high_V_low"],
                    }
                    for region, mask in masks.items():
                        if not mask.any():
                            continue
                        p = predicted[mask].astype(float)
                        t = truth[mask].astype(float)
                        norms = np.linalg.norm(p, axis=1) * np.linalg.norm(t, axis=1)
                        mean_error = np.square(p - t).sum(1) / den
                        dense_error = np.square(z[mask].astype(float) - drafts[-1][mask]).sum(1) / den
                        metrics.append(
                            {
                                "classification": "held-out-video predictor / dense oracle analysis",
                                "test": test,
                                "train": train,
                                "validation": validation,
                                "version": version,
                                "control": control or "aligned",
                                "k": k,
                                "region": region,
                                "tokens": int(mask.sum()),
                                "residual_MAE": float(abs(p - t).mean()),
                                "residual_cosine": float(
                                    np.divide(
                                        (p * t).sum(1),
                                        norms,
                                        out=np.zeros(len(p)),
                                        where=norms > 1e-12,
                                    ).mean()
                                ),
                                "corrected_error_mean": float(mean_error.mean()),
                                "direct_error_mean": float(d["B"][mask].mean()),
                                "corrected_error_dense": float(dense_error.mean()),
                                "direct_error_dense": float(d["L"][mask].mean()),
                                "parameters": sum(p.numel() for p in model.parameters()),
                                "train_seconds": duration,
                                "epochs": epochs,
                                "all3steps_predict_wall_s": elapsed,
                                "includes_cpu_feature_and_transfer": False,
                            }
                        )
                print(
                    "HEAD_EVALUATED",
                    test,
                    version,
                    control,
                    epochs,
                    duration,
                    flush=True,
                )
            del xt, yt, vx, vy, model, optimizer, x, xv
            torch.cuda.empty_cache()
    write(WORK / "training_history.json", curves)
    csv_rows(WORK / "training_history.csv", curves)
    write(WORK / "head_metrics.json", metrics)
    csv_rows(WORK / "head_metrics.csv", metrics)
    write(
        WORK / "head_feature_audit.json",
        {
            "v1": [
                "fixed64d current last-block hidden",
                "current draft96",
                "current-minus-previous draft96 (zero k1)",
                "current sigma",
                "has_previous flag",
            ],
            "v2_additions": [
                "same-frame ring hidden mean/max/distanceweightedmean",
                "same-step adjacent-video-time hidden mean",
                "visible reference latent at matching location",
                "draft-minus-ringdraftmean",
                "reference-present flag",
            ],
            "not_used": [
                "audio",
                "future drafts",
                "dense final input",
                "branch mean input",
                "full-four-step masks",
                "attention attribution sampled by future stability",
            ],
            "unavailable": [
                "full native sparse attention map",
                "reference hidden projection",
                "true attention coverage/value novelty; v3 not substituted with geometry",
            ],
            "projection": "same fixed seed22017/72021 projection across videos; projection never fit to labels",
            "no_random_token_split": True,
            "predictor_time": "head evaluation timer excludes CPU feature assembly; no online speed claim",
        },
    )
    print("TRAINING_COMPLETE", len(metrics), flush=True)


if __name__ == "__main__":
    main()
