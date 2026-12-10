"""Token-bootstrap discrimination, rank calibration and regional damage analyses."""

import argparse

import numpy as np
from common import SCENES, WORK, csv_rows, quadrants, write
from scipy.stats import spearmanr
from sklearn.metrics import (
    average_precision_score,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def evaluate(scores, loss, threshold, repeats, seed):
    label = (loss > threshold).astype(np.int64)
    n = len(label)
    positive = int(label.sum())
    negative = n - positive
    results = {}
    curves = {}
    calibration = []
    if not n:
        return {}, {}, [], {}
    valid = {name: value for name, value in scores.items() if np.isfinite(value).all()}
    orders = {name: np.argsort(-value, kind="stable") for name, value in valid.items()}
    ends = {name: np.r_[np.flatnonzero(np.diff(value[orders[name]]) != 0), n - 1] for name, value in valid.items()}
    rng = np.random.default_rng(seed)
    samples = {name: [] for name in valid}
    if positive and negative:
        for _ in range(repeats):
            weights = np.bincount(rng.integers(n, size=n), minlength=n)
            pos = int(weights @ label)
            neg = n - pos
            if not pos or not neg:
                continue
            for name, order in orders.items():
                tp = np.cumsum(weights[order] * label[order])[ends[name]].astype(float)
                total = np.cumsum(weights[order])[ends[name]].astype(float)
                fp = total - tp
                dtp = np.diff(np.r_[0.0, tp])
                dfp = np.diff(np.r_[0.0, fp])
                auc = np.sum(dfp * (tp + np.r_[0.0, tp[:-1]]) / 2) / pos / neg
                ap = np.sum(dtp * np.divide(tp, total, out=np.zeros_like(tp), where=total > 0)) / pos
                samples[name].append((auc, ap))
    for name, value in valid.items():
        rho = None if np.std(value) == 0 or np.std(loss) == 0 else float(spearmanr(value, loss).statistic)
        row = {
            "score": name,
            "tokens": n,
            "positive_tokens": positive,
            "positive_fraction": positive / n,
            "spearman": rho,
            "tau_L75_full_scene": threshold,
            "bootstrap_repeats_valid": len(samples[name]),
        }
        if positive and negative:
            auc = float(roc_auc_score(label, value))
            ap = float(average_precision_score(label, value))
            ci = np.quantile(samples[name], [0.025, 0.975], axis=0).T
            row.update(
                auroc=auc,
                auroc_low=float(ci[0, 0]),
                auroc_high=float(ci[0, 1]),
                pr_auc_ap=ap,
                pr_low=float(ci[1, 0]),
                pr_high=float(ci[1, 1]),
            )
            fpr, tpr, _ = roc_curve(label, value, drop_intermediate=True)
            prec, rec, _ = precision_recall_curve(label, value)
            curves.update(
                {
                    name + "_fpr": fpr,
                    name + "_tpr": tpr,
                    name + "_precision": prec,
                    name + "_recall": rec,
                }
            )
        else:
            row.update(
                auroc=None,
                auroc_low=None,
                auroc_high=None,
                pr_auc_ap=None,
                pr_low=None,
                pr_high=None,
            )
        for fraction in [0.1, 0.2, 0.3]:
            count = max(1, int(np.ceil(n * fraction)))
            row[f"top{int(fraction * 100)}_recall"] = None if not positive else float(label[orders[name][:count]].sum() / positive)
        for decile, ids in enumerate(np.array_split(np.argsort(value, kind="stable"), 10), 1):
            if len(ids):
                calibration.append(
                    {
                        "score": name,
                        "decile": decile,
                        "tokens": len(ids),
                        "score_mean": float(value[ids].mean()),
                        "loss_mean": float(loss[ids].mean()),
                        "loss_median": float(np.median(loss[ids])),
                        "high_loss_fraction": float(label[ids].mean()),
                    }
                )
        results[name] = row
    arrays = {name: np.array(values) for name, values in samples.items()}
    return results, curves, calibration, arrays


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--bootstrap", type=int, default=1000)
    a = parser.parse_args()
    out = WORK / "statistics"
    out.mkdir(exist_ok=True)
    rows = []
    quads = []
    cal = []
    comparison = []
    for scene in SCENES:
        masks = dict(np.load(WORK / "data" / scene / "regions.npz"))
        for k in [1, 2, 3]:
            d = np.load(WORK / "data" / scene / f"k{k}.npz")
            tau = float(np.quantile(d["L"], 0.75))
            scores = {s: d[s] for s in ["S", "V", "R"]}
            if k > 1:
                scores["S_causal"] = d["S_causal"]
            for region, mask in masks.items():
                ss = {name: value[mask] for name, value in scores.items()}
                m, curve, reliability, boot = evaluate(ss, d["L"][mask], tau, a.bootstrap, 10000 + k)
                for r in m.values():
                    rows.append(
                        {
                            "classification": "dense oracle analysis",
                            "scene": scene,
                            "k": k,
                            "region": region,
                            "S3_is_label_identity": k == 3,
                            **r,
                        }
                    )
                for r in reliability:
                    cal.append({"scene": scene, "k": k, "region": region, **r})
                np.savez_compressed(out / f"{scene}_k{k}_{region}_curves.npz", **curve)
                np.savez_compressed(out / f"{scene}_k{k}_{region}_bootstrap.npz", **boot)
                for left, right in [("R", "V"), ("R", "S"), ("V", "S")] + ([("R", "S_causal")] if k > 1 else []):
                    if len(boot.get(left, [])):
                        delta = boot[left] - boot[right]
                        ci = np.quantile(delta, [0.025, 0.975], axis=0).T
                        comparison.append(
                            {
                                "scene": scene,
                                "k": k,
                                "region": region,
                                "left": left,
                                "right": right,
                                "auroc_difference": m[left]["auroc"] - m[right]["auroc"],
                                "auroc_diff_low": float(ci[0, 0]),
                                "auroc_diff_high": float(ci[0, 1]),
                                "pr_difference": m[left]["pr_auc_ap"] - m[right]["pr_auc_ap"],
                                "pr_diff_low": float(ci[1, 0]),
                                "pr_diff_high": float(ci[1, 1]),
                            }
                        )
            for extreme in [False, True]:
                partition = quadrants(d["S"], d["V"], extreme)
                for region, rmask in masks.items():
                    for name, mask in partition.items():
                        mask = mask & rmask
                        count = int(mask.sum())
                        base = {
                            "scene": scene,
                            "k": k,
                            "region": region,
                            "partition": "quartile_tails" if extreme else "median_exhaustive",
                            "quadrant": name,
                            "tokens": count,
                            "fraction_of_region": count / int(rmask.sum()),
                            "high_L_fraction": float((d["L"][mask] > tau).mean()) if count else None,
                            "mean_L": float(d["L"][mask].mean()) if count else None,
                        }
                        if count and 0 < int((d["L"][mask] > tau).sum()) < count:
                            for score in ["V", "R"]:
                                base[score + "_auroc"] = float(roc_auc_score(d["L"][mask] > tau, d[score][mask]))
                                base[score + "_AP"] = float(average_precision_score(d["L"][mask] > tau, d[score][mask]))
                        quads.append(base)
            write(
                out / f"{scene}_k{k}.json",
                {
                    "classification": "dense oracle analysis",
                    "scene": scene,
                    "k": k,
                    "threshold": tau,
                    "label": "L > full-scene step-specific75th percentile",
                    "metrics": [r for r in rows if r["scene"] == scene and r["k"] == k],
                    "S_leakage": "S uses next draft; k3 S=L exactly. S_causal uses current and previous draft.",
                },
            )
            print(
                "STATISTICS_DONE",
                scene,
                k,
                [(r["score"], round(r["auroc"], 4)) for r in rows if r["scene"] == scene and r["k"] == k and r["region"] == "all"],
                flush=True,
            )
    write(out / "metrics.json", rows)
    csv_rows(out / "metrics.csv", rows)
    write(out / "quadrants.json", quads)
    csv_rows(out / "quadrants.csv", quads)
    write(out / "reliability.json", cal)
    csv_rows(out / "reliability.csv", cal)
    write(out / "paired_differences.json", comparison)
    csv_rows(out / "paired_differences.csv", comparison)


if __name__ == "__main__":
    main()
