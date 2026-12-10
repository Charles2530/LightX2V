"""Branch risk versus a distinct dense-terminal freezing-damage oracle."""

import argparse
import csv
import json
import shutil
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import average_precision_score, roc_auc_score

WORK = Path(__file__).resolve().parent
SOURCE = Path("/mnt/afs_1/charles/experiments/context_saturation_20261130")


def bootstrap(scores, labels, repeats, seed):
    """Exact weighted rank metrics under paired ordinary token bootstrap."""
    n = len(labels)
    orders = {name: np.argsort(-values, kind="stable") for name, values in scores.items()}
    ends = {name: np.r_[np.flatnonzero(np.diff(values[orders[name]]) != 0), n - 1] for name, values in scores.items()}
    samples = {name: [] for name in scores}
    rng = np.random.default_rng(seed)
    for _ in range(repeats):
        weights = np.bincount(rng.integers(n, size=n), minlength=n)
        positives = float(weights @ labels)
        negatives = n - positives
        if positives == 0 or negatives == 0:
            continue
        for name, order in orders.items():
            tp = np.cumsum(weights[order] * labels[order])[ends[name]].astype(float)
            total = np.cumsum(weights[order])[ends[name]].astype(float)
            fp = total - tp
            dtp = np.diff(np.r_[0, tp])
            dfp = np.diff(np.r_[0, fp])
            auc = np.sum(dfp * (tp + np.r_[0, tp[:-1]]) / 2) / positives / negatives
            ap = np.sum(dtp * np.divide(tp, total, out=np.zeros_like(tp), where=total > 0)) / positives
            samples[name].append((auc, ap))
    result = {}
    for name, values in scores.items():
        point = [roc_auc_score(labels, values), average_precision_score(labels, values)]
        result[name] = {"auroc": float(point[0]), "pr_auc_ap": float(point[1]), "ci95": np.quantile(samples[name], [0.025, 0.975], axis=0).T.tolist()}
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--ids", nargs="+", default=["T04_TEXT", "I02_FACE", "F01_CLAP"])
    parser.add_argument("--bootstrap", type=int, default=1000)
    args = parser.parse_args()
    torch.set_num_threads(8)
    out = WORK / "offline"
    out.mkdir(exist_ok=True)
    all_rows = []
    for scene in args.ids:
        saved = WORK / "raw_latents" / scene
        saved.mkdir(parents=True, exist_ok=True)
        for path in [SOURCE / scene / "dense_drafts.pt", *sorted((SOURCE / scene).glob("full_k*_b*.pt"))]:
            dest = saved / path.name
            if not dest.exists():
                shutil.copy2(path, dest)
        dense = torch.load(saved / "dense_drafts.pt", map_location="cpu", weights_only=True)
        cv = dense["geometry"]["num_condition_video_rows"]
        drafts = [s["video"][cv:].double().numpy() for s in dense["snapshots"]]
        final = drafts[-1]
        denominator = float(np.median(np.linalg.norm(final, axis=1)) ** 2)
        d23 = np.linalg.norm(drafts[2] - drafts[1], axis=1) / np.sqrt(denominator)
        records = []
        for k in [1, 2, 3]:
            y = np.stack([torch.load(saved / f"full_k{k}_b{b}.pt", map_location="cpu", weights_only=True)["video"][cv:].double().numpy() for b in range(8)])
            mean = y.mean(0)
            variance = y.var(0, ddof=1).sum(1) / denominator
            risk = ((y - drafts[k - 1]) ** 2).sum(2).mean(0) / denominator
            loss = ((final - drafts[k - 1]) ** 2).sum(1) / denominator
            bias = ((mean - drafts[k - 1]) ** 2).sum(1) / denominator
            identity_error = float(np.max(abs(risk - (7 / 8 * variance + bias))))
            assert identity_error < 1e-10
            tau = float(np.quantile(loss, 0.75))
            labels = loss > tau
            scores = {"d23_retrospective": d23, "V": variance, "R": risk}
            causal = None if k == 1 else np.linalg.norm(drafts[k - 1] - drafts[k - 2], axis=1) / np.sqrt(denominator)
            if causal is not None:
                scores["adjacent_causal"] = causal
            metrics = bootstrap(scores, labels, args.bootstrap, 94000 + k)
            hi = d23 >= np.quantile(d23, 0.75)
            low = variance <= np.quantile(variance, 0.25)
            quadrant = hi & low
            quadratic_loss_fraction = float(labels[quadrant].mean()) if quadrant.any() else None
            record = {
                "scene": scene,
                "forward": k,
                "n_tokens": len(loss),
                "tau_L75": tau,
                "positive_fraction": float(labels.mean()),
                "normalizer": denominator,
                "risk_identity_max_error": identity_error,
                "metrics": metrics,
                "large_difference_low_variance": {"count": int(quadrant.sum()), "fraction": float(quadrant.mean()), "high_loss_fraction": quadratic_loss_fraction},
                "bootstrap": {"repeats": args.bootstrap, "unit": "token", "tau_fixed_from_original_tokens": True, "pr_auc": "average precision, stepwise precision-recall area"},
            }
            np.savez_compressed(
                out / f"{scene}_k{k}.npz",
                mean=mean.astype(np.float32),
                V=variance,
                R=risk,
                L=loss,
                d23=d23,
                adjacent_causal=np.array([]) if causal is None else causal,
                labels=labels,
                quadrant=quadrant,
            )
            records.append(record)
            for method, m in metrics.items():
                all_rows.append(
                    {
                        "scene": scene,
                        "k": k,
                        "method": method,
                        "auroc": m["auroc"],
                        "auroc_low": m["ci95"][0][0],
                        "auroc_high": m["ci95"][0][1],
                        "pr_auc": m["pr_auc_ap"],
                        "pr_low": m["ci95"][1][0],
                        "pr_high": m["ci95"][1][1],
                        "quadrant_n": int(quadrant.sum()),
                        "quadrant_high_L": quadratic_loss_fraction,
                    }
                )
            print("OFFLINE_DONE", scene, k, json.dumps(record), flush=True)
            del y
        (out / f"{scene}.json").write_text(json.dumps(records, indent=2) + "\n")
    with (out / ("metrics_" + "_".join(args.ids) + ".csv")).open("w") as file:
        writer = csv.DictWriter(file, fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)


if __name__ == "__main__":
    main()
