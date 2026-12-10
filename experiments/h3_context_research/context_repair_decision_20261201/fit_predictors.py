"""Analytic predictions and two-scene training, one-scene test ridge residuals."""

import json
import time

import numpy as np
from common import SCENES, WORK, csv_rows, write
from method_predictors import analytic, features

VARIANTS = [
    "self",
    "spatial",
    "reference",
    "spatial_reference",
    "spatial_reference_temporal",
]


def main():
    for scene in SCENES:
        f = WORK / "data" / scene
        drafts = np.load(f / "drafts_raw.npy")
        condition = np.load(f / "condition_rows.npy")
        g = json.loads((f / "geometry.json").read_text())
        shape = (g["num_latent_frames"], 24, 42)
        for k in [1, 2, 3]:
            predictions, confidence = analytic(drafts, k, shape, condition)
            out = f / f"predictions_k{k}"
            out.mkdir(exist_ok=True)
            predictions["oracle"] = np.load(f / f"k{k}.npz")["mean"]
            for name, z in predictions.items():
                np.save(out / f"{name}.npy", z)
            write(f / f"motion_k{k}.json", confidence)
        print("ANALYTIC_DONE", scene, flush=True)
    folds = []
    stats = []
    dest = WORK / "predictor_checkpoints"
    dest.mkdir(exist_ok=True)
    for test in SCENES:
        train = [s for s in SCENES if s != test]
        folds.append(
            {
                "train": train,
                "test": [test],
                "validation": [],
                "alpha": "fixed covariance regularizer0.01; not tuned using test",
                "split_unit": "entire scene/video",
                "audio": False,
            }
        )
        for variant in VARIANTS:
            x = []
            y = []
            for scene in train:
                f = WORK / "data" / scene
                drafts = np.load(f / "drafts_raw.npy")
                rng = np.random.default_rng(1701)
                n = drafts.shape[1]
                for k in [1, 2, 3]:
                    ids = rng.choice(n, min(n, 8192), replace=False)
                    x.append(features(scene, k, variant)[ids])
                    y.append((np.load(f / f"k{k}.npz")["mean"] - drafts[k - 1])[ids])
            x = np.concatenate(x).astype(float)
            y = np.concatenate(y).astype(float)
            mean = x.mean(0)
            scale = np.maximum(x.std(0), 0.001)
            xn = (x - mean) / scale
            ym = y.mean(0)
            start = time.perf_counter()
            coef = np.linalg.solve(
                xn.T @ xn / len(xn) + np.eye(xn.shape[1]) * 0.01,
                xn.T @ (y - ym) / len(xn),
            )
            trainerr = float(np.square(xn @ coef + ym - y).mean())
            duration = time.perf_counter() - start
            np.savez_compressed(
                dest / f"{test}_ridge_{variant}.npz",
                coef=coef,
                feature_mean=mean,
                feature_scale=scale,
                residual_intercept=ym,
                alpha=np.array(0.01),
            )
            for k in [1, 2, 3]:
                f = WORK / "data" / test
                current = np.load(f / "drafts_raw.npy", mmap_mode="r")[k - 1]
                xx = features(test, k, variant)
                delta = ((xx - mean) / scale @ coef + ym).astype(np.float32)
                np.save(f / f"predictions_k{k}" / f"ridge_{variant}.npy", current + delta)
            stats.append(
                {
                    "test": test,
                    "train": train,
                    "variant": variant,
                    "train_tokens": len(x),
                    "feature_dim": x.shape[1],
                    "parameters": coef.size + ym.size,
                    "fit_seconds": duration,
                    "train_residual_MSE": trainerr,
                    "validation_loss": None,
                    "test_seen_during_fit": False,
                }
            )
            print("RIDGE_DONE", test, variant, duration, flush=True)
    write(WORK / "splits.json", folds)
    write(WORK / "ridge_training.json", stats)
    csv_rows(WORK / "ridge_training.csv", stats)


if __name__ == "__main__":
    main()
