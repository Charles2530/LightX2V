"""Paired bootstrap over (prompt, seed), with direction specified per metric."""

import json
from pathlib import Path

import numpy as np


def paired_summary(baseline, candidate, metric, higher_is_better=True):
    a = {(r["id"], r["seed"]): r for r in baseline}
    b = {(r["id"], r["seed"]): r for r in candidate}
    pairs = sorted(a.keys() & b.keys())
    values = np.array([b[k][metric] - a[k][metric] for k in pairs if a[k].get(metric) is not None and b[k].get(metric) is not None], dtype=float)
    values = values[np.isfinite(values)]
    if not len(values):
        return {"metric": metric, "n_pairs": 0, "status": "missing"}
    rng = np.random.default_rng(20261124)
    boot = rng.choice(values, size=(10000, len(values)), replace=True).mean(axis=1)
    direction = 1 if higher_is_better else -1
    return {
        "metric": metric,
        "n_pairs": len(values),
        "mean_delta_candidate_minus_baseline": float(values.mean()),
        "ci95": np.quantile(boot, [0.025, 0.975]).tolist(),
        "bootstrap_resamples": 10000,
        "win_rate": float(np.mean(values * direction > 0)),
        "tie_rate": float(np.mean(values == 0)),
        "higher_is_better": higher_is_better,
        "bootstrap_unit": "prompt,seed pair; no independence claim across seeds of same prompt",
    }


def noise_floor(rows, metric):
    grouped = {}
    for row in rows:
        value = row.get(metric)
        if value is not None and np.isfinite(value):
            grouped.setdefault(row["id"], []).append(float(value))
    stds = {pid: float(np.std(values, ddof=1)) for pid, values in grouped.items() if len(values) == 3}
    return {
        "metric": metric,
        "n_complete_prompts": len(stds),
        "seeds_per_prompt": 3,
        "std_by_prompt": stds,
        "pooled_within_prompt_seed_std": float(np.sqrt(np.mean(np.square(list(stds.values()))))) if stds else None,
        "equivalence_half_width": float(0.5 * np.sqrt(np.mean(np.square(list(stds.values()))))) if stds else None,
    }


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser()
    p.add_argument("--metrics-root", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rows = [json.loads(p.read_text()) for p in args.metrics_root.glob("*/seed_*.json")]
    metrics = [
        "subject_consistency",
        "background_consistency",
        "musiq",
        "aesthetic",
        "highpass_temporal_mad",
        "integrated_lufs",
        "true_peak_4x_dbtp",
        "first_psnr_db",
        "last_psnr_db",
        "first_lpips_256x448",
        "last_lpips_256x448",
        "clap_similarity",
        "desync",
        "face_identity_cosine",
    ]
    result = {
        "n_samples": len(rows),
        "n_prompts": len({r["id"] for r in rows}),
        "noise_floor": [noise_floor(rows, k) for k in metrics],
        "rule": "paired CI95 wholly inside +/-0.5 pooled within-prompt seed std; manual GSB and missing metrics are separate gates",
    }
    args.output.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
