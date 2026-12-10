"""Paired real latency, realized row budgets, qualification gains, and quality; no oracle speed."""

import json
from collections import defaultdict

import numpy as np
import torch
from common import SEEDS, SPLITS, WORK, csv_rows, region_masks, write

METRICS = [
    "musiq_full",
    "musiq_local",
    "laplacian_full",
    "laplacian_local",
    "pixel_L1_full",
    "pixel_L1_local",
    "pixel_L2_local",
    "laplacian_error_local",
    "subject_consistency",
    "background_consistency",
    "aesthetic",
    "fft_high_frequency_ratio",
    "raft_mean_flow_pixels",
    "highpass_temporal_mad",
    "integrated_lufs",
]


def main():
    torch.set_num_threads(8)
    params = json.loads((WORK / "frozen_parameters.json").read_text())
    timings = [json.loads(p.read_text()) for p in (WORK / "closed").glob("point*/*/*/*/timing.json")]
    measured = [r for r in timings if r["phase"] == "measured"]
    write(WORK / "all_timings.json", timings)
    groups = defaultdict(list)
    for r in measured:
        groups[r["point"], r["scene"], r["seed"], r["method"]].append(r)
    rows = []
    curves = []
    paired = []
    for (point, scene, seed, method), rs in groups.items():
        req = np.array([r["request_s"] for r in rs])
        dit = np.array([r["dit_s"] for r in rs])
        curve = rs[0]["curve"]
        tr = torch.load(WORK / "trajectories" / scene / f"seed_{seed}/trajectory.pt", weights_only=True)
        n = len(tr["drafts"][0])
        dn = np.mean([r["request_s"] for r in groups.get((1, scene, seed, "dense"), rs)])
        fr = np.mean([r["request_s"] for r in groups.get((1, scene, seed, "freeze"), rs)])
        row = dict(
            point=point,
            scene=scene,
            seed=seed,
            method=method,
            classification="real inference",
            repeats=len(rs),
            request_mean_s=float(req.mean()),
            request_std_s=float(req.std(ddof=1)) if len(rs) > 1 else None,
            dit_mean_s=float(dit.mean()),
            dit_std_s=float(dit.std(ddof=1)) if len(rs) > 1 else None,
            speed_vs_dense=dn / req.mean(),
            speed_vs_freeze=fr / req.mean(),
            peak_allocated_gib=max(r["peak_allocated_gib"] for r in rs),
            target_tokens=n,
        )
        for k in ["policy_s", "pack_s", "match_correct_s", "verification_s", "guide_setup_s"]:
            row[k.removesuffix("_s") + "_mean_ms"] = float(np.mean([r.get(k, 0) for r in rs]) * 1000)
        row["guide_layers_executed_mean"] = float(np.mean([r.get("guide_layers_executed", 0) for r in rs]))
        row["guide_attention_correction_mean_ms"] = float(np.mean([r.get("guide_attention_correction_ms", 0) for r in rs]))
        row["first_committed_fraction"] = sum(c.get("first_new", 0) for c in curve) / n
        row["first_safe_fraction"] = 0.0
        row["first_precision"] = None
        rp = WORK / "closed" / f"point{point}" / scene / f"seed_{seed}" / f"{method}_measured0/records.pt"
        if rp.exists():
            rec = torch.load(rp, weights_only=True)[0]
            selected = rec["first_new"]
            value = rec.get("submitted_rows", rec["draft"])
            scale = tr["drafts"][0].norm(dim=1).median().square() / 96
            error = (value - tr["drafts"][3]).square().mean(1) / scale
            good = error <= params["tolerances"]["1"][point]
            row["first_safe_fraction"] = float((good & selected).sum() / n)
            shape = (tr["geometry"]["num_latent_frames"], 24, 42)
            background = torch.from_numpy(region_masks(scene, shape)["background"])
            nonanchor = torch.ones(shape, dtype=torch.bool)
            if len(tr["condition"]):
                nonanchor[0] = False
                if len(tr["condition"]) > 1008:
                    nonanchor[-1] = False
            mask = background & nonanchor.flatten()
            row["first_safe_background_nonanchor_fraction_full"] = float((good & selected & mask).sum() / n)
            row["first_actual_background_nonanchor_fraction_full"] = float((selected & mask).sum() / n)
            row["first_false_fraction"] = float(((~good) & selected).sum() / n)
            row["first_precision"] = float(good[selected].float().mean()) if selected.any() else None
        row["target_token_forwards"] = sum(c["active_rows"] for c in curve) if curve else (3 if method == "HHH" else 4) * n
        row["context_token_forwards"] = sum(c["context_rows"] for c in curve)
        row["actual_packed_ratio_vs_dense4"] = (row["target_token_forwards"] + row["context_token_forwards"]) / (4 * n)
        row["last_forward_active_fraction"] = curve[-1]["active_rows"] / n if curve else 1.0
        for c in curve:
            curves.append(dict(point=point, scene=scene, seed=seed, method=method, **c))
        name = method if point == 1 else f"{method}_p{point}"
        for fname in ["quality.json", "extended_quality.json"]:
            f = WORK / "jobs" / f"{scene}_seed{seed}" / name / fname
            if f.exists():
                q = json.loads(f.read_text())
                row.update({k: q[k] for k in METRICS if k in q})
        rows.append(row)
        if point == 1 and method != "freeze":
            matched = []
            for r in rs:
                base = next((x for x in groups.get((1, scene, seed, "freeze"), []) if x["repeat"] == r["repeat"]), None)
                if base:
                    matched.append(r["request_s"] - base["request_s"])
            if matched:
                paired.append(
                    dict(
                        scene=scene,
                        seed=seed,
                        method=method,
                        n=len(matched),
                        paired_difference_ms=float(np.mean(matched) * 1000),
                        paired_difference_sd_ms=float(np.std(matched, ddof=1) * 1000) if len(matched) > 1 else None,
                    )
                )
    for row in rows:
        dense = next((r for r in rows if r["point"] == 1 and r["scene"] == row["scene"] and r["seed"] == row["seed"] and r["method"] == "dense"), None)
        if dense:
            for metric in METRICS:
                if metric in row and metric in dense and row[metric] is not None and dense[metric] is not None:
                    row[metric + "_delta_vs_dense"] = row[metric] - dense[metric]
                    dvals = [r[metric] for r in rows if r["point"] == 1 and r["scene"] == row["scene"] and r["method"] == "dense" and r.get(metric) is not None]
                    sigma = float(np.std(dvals, ddof=1)) if len(dvals) > 1 else 0
                    row[metric + "_delta_sigma_n2"] = (row[metric] - dense[metric]) / sigma if sigma > 1e-9 else None
                    row[metric + "_dense_seed_sigma_n2"] = sigma
            if row.get("laplacian_full") is not None:
                row["laplacian_full_relative_pct"] = 100 * (row["laplacian_full"] / dense["laplacian_full"] - 1)
        base = next((r for r in rows if r["point"] == 1 and r["scene"] == row["scene"] and r["seed"] == row["seed"] and r["method"] == "freeze"), None)
        if base:
            row["extra_target_token_steps_vs_freeze"] = base["target_token_forwards"] - row["target_token_forwards"]
            row["extra_packed_token_steps_vs_freeze"] = base["target_token_forwards"] + base["context_token_forwards"] - row["target_token_forwards"] - row["context_token_forwards"]
    csv_rows(WORK / "per_prompt_results.csv", rows)
    csv_rows(WORK / "active_curves.csv", curves)
    csv_rows(WORK / "paired_latency.csv", paired)
    overall = []
    for point, method in sorted({(r["point"], r["method"]) for r in rows}):
        sub = [r for r in rows if r["point"] == point and r["method"] == method and r["scene"] in SPLITS["test"]]
        if not sub:
            continue
        out = dict(point=point, method=method, prompts=len({r["scene"] for r in sub}), videos=len(sub), classification="real inference")
        for key in list(sub[0]):
            vals = [r[key] for r in sub if isinstance(r.get(key), (int, float)) and r.get(key) is not None]
            if vals and key not in ["point", "seed"]:
                out[key] = float(np.mean(vals))
        out["speed_vs_dense"] = np.mean([r["request_mean_s"] for r in rows if r["point"] == 1 and r["method"] == "dense" and r["scene"] in SPLITS["test"]]) / out["request_mean_s"]
        out["speed_vs_freeze"] = np.mean([r["request_mean_s"] for r in rows if r["point"] == 1 and r["method"] == "freeze" and r["scene"] in SPLITS["test"]]) / out["request_mean_s"]
        out["request_between_video_sd_s"] = float(np.std([r["request_mean_s"] for r in sub], ddof=1)) if len(sub) > 1 else None
        out["request_repeat_sd_mean_s"] = float(np.mean([r["request_std_s"] for r in sub if r["request_std_s"] is not None])) if any(r["request_std_s"] is not None for r in sub) else None
        out["peak_allocated_gib"] = max(r["peak_allocated_gib"] for r in sub)
        overall.append(out)
    csv_rows(WORK / "main_table.csv", overall)
    # Same-budget pairs use actual complete target+context row curves, never estimated FLOPs.
    budget = []
    for scene in SPLITS["test"]:
        for seed in SEEDS:
            base = next((r for r in rows if r["point"] == 1 and r["scene"] == scene and r["seed"] == seed and r["method"] == "freeze"), None)
            if base is None:
                continue
            bcurve = [r for r in curves if r["point"] == 1 and r["scene"] == scene and r["seed"] == seed and r["method"] == "freeze"]
            for method in ["first", "verify", "guide", "joint"]:
                row = next((r for r in rows if r["point"] == 1 and r["scene"] == scene and r["seed"] == seed and r["method"] == method), None)
                if row is None:
                    continue
                curve = [r for r in curves if r["point"] == 1 and r["scene"] == scene and r["seed"] == seed and r["method"] == method]
                exact = [(c["active_rows"], c["context_rows"]) for c in curve] == [(c["active_rows"], c["context_rows"]) for c in bcurve]
                out = dict(
                    scene=scene,
                    seed=seed,
                    method=method,
                    exact_same_each_forward_row_budget=exact,
                    target_step_change=row["target_token_forwards"] - base["target_token_forwards"],
                    support_step_change=row["context_token_forwards"] - base["context_token_forwards"],
                    request_change_ms=1000 * (row["request_mean_s"] - base["request_mean_s"]),
                )
                for metric in METRICS:
                    if row.get(metric) is not None and base.get(metric) is not None:
                        out[metric + "_change_vs_freeze"] = row[metric] - base[metric]
                budget.append(out)
    csv_rows(WORK / "same_budget_comparison.csv", budget)
    effects = []
    accepts = []
    attribution = []
    for scene in SPLITS["test"]:
        for seed in SEEDS:
            root = WORK / "closed/point1" / scene / f"seed_{seed}"
            tr = torch.load(WORK / "trajectories" / scene / f"seed_{seed}/trajectory.pt", weights_only=True)
            final = tr["drafts"][3]
            n = len(final)
            shape = (tr["geometry"]["num_latent_frames"], 24, 42)
            records = {}
            for method in ["freeze", "first", "verify", "guide", "joint"]:
                path = root / f"{method}_measured0/records.pt"
                if not path.exists():
                    continue
                records[method] = torch.load(path, weights_only=True)
                for rec in records[method]:
                    k = rec["k"]
                    scale = tr["drafts"][k - 1].norm(dim=1).median().square() / 96
                    submitted = rec.get("submitted_rows", rec["draft"])
                    new = rec["first_new"] | rec["native_new"]
                    old = records[method][k - 2]["committed"] if k > 1 else torch.zeros(n, dtype=torch.bool)
                    new = rec["committed"] & ~old
                    err = (submitted - final).square().mean(1) / scale
                    for pt, tol in enumerate(params["tolerances"][str(k)]):
                        for region, mask in region_masks(scene, shape).items():
                            m = new & torch.from_numpy(mask)
                            accepts.append(
                                dict(
                                    scene=scene,
                                    seed=seed,
                                    method=method,
                                    k=k,
                                    point=pt,
                                    region=region,
                                    new_committed=int(m.sum()),
                                    new_committed_fraction_full=float(m.sum() / n),
                                    actual_precision=float((err[m] <= tol).float().mean()) if m.any() else None,
                                    error_mean=float(err[m].mean()) if m.any() else None,
                                    classification="real inference committed value vs normal dense same seed",
                                )
                            )
            basepath = root / "freeze_measured0/freeze_at.pt"
            if basepath.exists():
                bat = torch.load(basepath, weights_only=True)
                for method in ["first", "verify", "guide", "joint"]:
                    path = root / f"{method}_measured0/freeze_at.pt"
                    if not path.exists():
                        continue
                    at = torch.load(path, weights_only=True)
                    delta = bat - at
                    for region, mask in region_masks(scene, shape).items():
                        m = torch.from_numpy(mask)
                        attribution.append(
                            dict(
                                scene=scene,
                                seed=seed,
                                method=method,
                                region=region,
                                new_earlier_tokens=int(((delta > 0) & m).sum()),
                                lost_earlier_tokens=int(((delta < 0) & m).sum()),
                                saved1=int(((delta == 1) & m).sum()),
                                saved2=int(((delta == 2) & m).sum()),
                                saved3=int(((delta == 3) & m).sum()),
                                gross_saved_token_steps=int(delta[m].clamp_min(0).sum()),
                                lost_token_steps=int((-delta[m]).clamp_min(0).sum()),
                                net_saved_token_steps=int(delta[m].sum()),
                                classification="real inference target independent updates; support compute reported separately",
                            )
                        )
            for base, method in [("verify", "guide"), ("first", "joint"), ("freeze", "guide")]:
                if base not in records or method not in records:
                    continue
                b = records[base][2]
                m = records[method][2]
                U = ~b["committed"] | b["native_new"]
                # U must be the same pre-forward3 set, not after-verification set.
                U = ~records[base][1]["committed"]
                sameS = torch.equal(records[base][1]["committed"], records[method][1]["committed"])
                scale = tr["drafts"][2].norm(dim=1).median().square() / 96
                eb = (b["draft"] - final).square().mean(1) / scale
                em = (m["draft"] - final).square().mean(1) / scale
                for pt, tol in enumerate(params["tolerances"]["3"]):
                    for region, mask in region_masks(scene, shape).items():
                        selected = U & torch.from_numpy(mask)
                        helped = selected & (eb > tol) & (em <= tol)
                        harmed = selected & (eb <= tol) & (em > tol)
                        effects.append(
                            dict(
                                scene=scene,
                                seed=seed,
                                baseline=base,
                                method=method,
                                point=pt,
                                region=region,
                                U_tokens=int(selected.sum()),
                                same_pre_forward3_S=sameS,
                                new_qualified=int(helped.sum()),
                                harmed=int(harmed.sum()),
                                net_new=int(helped.sum() - harmed.sum()),
                                net_fraction_full=float((helped.sum() - harmed.sum()) / n),
                                baseline_error=float(eb[selected].mean()) if selected.any() else None,
                                method_error=float(em[selected].mean()) if selected.any() else None,
                                classification="real inference draft evaluation; sameS control indicated",
                            )
                        )
    csv_rows(WORK / "closed_draft_effect.csv", effects)
    csv_rows(WORK / "commit_precision.csv", accepts)
    csv_rows(WORK / "row_budget_attribution.csv", attribution)
    print("AGGREGATED", len(rows), len(measured), len(effects), flush=True)


if __name__ == "__main__":
    main()
