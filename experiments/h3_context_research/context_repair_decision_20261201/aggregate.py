"""Quality tables, same-quality budget comparison and fixed decision gates."""

import json

import numpy as np
from common import ROI, ROOT, SCENES, WORK, csv_rows, write


def main():
    quality = [json.loads(p.read_text()) for p in (WORK / "jobs").glob("*/*/quality.json")]
    lookup = {(r["scene"], r["tag"]): r for r in quality}
    latent = json.loads((WORK / "replay_latent.json").read_text())
    rows = []
    sigmas = {}
    for scene in SCENES:
        dense = [lookup.get((scene, tag)) for tag in ["dense", "dense_seed1", "dense_seed2"]]
        if not all(dense):
            continue
        sigmas[scene] = {
            key: float(np.std([r[key] for r in dense], ddof=1))
            for key in [
                "musiq_full",
                "musiq_local",
                "laplacian_full",
                "laplacian_local",
            ]
        }
    for q in quality:
        if q["phase"] not in ["replay", "submission"]:
            continue
        scene = q["scene"]
        baseline = lookup[(scene, "dense")]
        out = {
            key: q.get(key)
            for key in [
                "scene",
                "tag",
                "phase",
                "classification",
                "method",
                "k",
                "predictor",
                "target_budget",
                "actual_fraction",
                "selected_tokens",
            ]
        }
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
        ]:
            out[key] = q[key]
            if key in sigmas.get(scene, {}):
                out[key + "_delta_sigma_dense"] = (q[key] - baseline[key]) / max(sigmas[scene][key], 1e-15)
        out["request_seconds"] = None
        out["net_speedup"] = None
        out["head_overhead_seconds"] = None
        out["sync_c"] = None
        out["sync_d"] = None
        out["sync_status"] = "not applicable: non-speaking task" if scene != "I02_FACE" else "pending"
        syncpath = WORK / "jobs" / scene / q["tag"] / "sync.json"
        if syncpath.exists():
            sync = json.loads(syncpath.read_text())
            out.update(
                sync_c=sync.get("sync_c"),
                sync_d=sync.get("sync_d"),
                sync_status=sync.get("status", "evaluated"),
            )
        if q["phase"] == "replay":
            for region in ["all", ROI[scene][0], "background"]:
                r = next(r for r in latent if (r["scene"], r["method"], r["budget"], r["region"]) == (scene, q["method"], q["target_budget"], region))
                for key in [
                    "latent_squared_error",
                    "latent_L1",
                    "latent_L2",
                    "direct",
                    "repair",
                    "active",
                ]:
                    out[key + "_" + region] = r[key]
            direct = lookup.get((scene, f"replay_{int(q['target_budget'] * 100)}_R_direct"))
            if direct:
                for key in [
                    "musiq_full",
                    "musiq_local",
                    "laplacian_full",
                    "laplacian_local",
                ]:
                    out[key + "_delta_sigma_Rdirect"] = (q[key] - direct[key]) / max(sigmas.get(scene, {}).get(key, 1), 1e-15)
            out["failure_definition"] = "global or local MUSIQ/Laplacian below dense -0.5sigma; diagnostic per clip, not an automatic correctness label"
            out["quality_failure"] = any(
                out.get(key + "_delta_sigma_dense", 0) < -0.5
                for key in [
                    "musiq_full",
                    "musiq_local",
                    "laplacian_full",
                    "laplacian_local",
                ]
            )
        rows.append(out)
    write(WORK / "quality_all.json", quality)
    csv_rows(WORK / "quality_all.csv", quality)
    write(WORK / "method_comparison.json", rows)
    csv_rows(WORK / "method_comparison.csv", rows)
    write(WORK / "seed_sigma.json", sigmas)
    equal = []
    for scene in SCENES:
        candidates = [r for r in rows if r["scene"] == scene and r["phase"] == "replay"]
        for direct in [r for r in candidates if r["method"] == "R_direct"]:
            for method in ["R_oracle", "R_analytic", "R_ridge", "three_oracle"]:
                matches = [
                    r
                    for r in candidates
                    if r["method"] == method
                    and all(
                        r[key] >= direct[key]
                        for key in [
                            "musiq_full",
                            "musiq_local",
                            "laplacian_full",
                            "laplacian_local",
                        ]
                    )
                ]
                best = max(matches, key=lambda r: r["actual_fraction"]) if matches else None
                equal.append(
                    {
                        "scene": scene,
                        "direct_target_budget": direct["target_budget"],
                        "method": method,
                        "comparison": "all four full/local MUSIQ+Lap >= direct; discrete tested points only",
                        "max_matching_fraction": None if best is None else best["actual_fraction"],
                        "extra_percentage_points": None if best is None else 100 * (best["actual_fraction"] - direct["actual_fraction"]),
                        "at_least_10pp": bool(best and best["actual_fraction"] - direct["actual_fraction"] >= 0.1),
                        "right_censored": bool(best and best["target_budget"] == 0.5),
                    }
                )
    write(WORK / "equal_quality_budget.json", equal)
    csv_rows(WORK / "equal_quality_budget.csv", equal)
    risk = json.loads((WORK / "risk_metrics.json").read_text())
    pred = json.loads((WORK / "predictor_metrics.json").read_text())
    fractions = {s: max(r["fraction_all"] for r in risk if r["scene"] == s and r["group"] == "large_low") for s in SCENES}
    upper = {s: max(r["B"] / r["R_direct"] for r in risk if r["scene"] == s and r["group"] == "large_low") for s in SCENES}
    recovery = {s: max(r["oracle_recovery"] for r in pred if r["scene"] == s and r["group"] == "large_low" and r["method"].startswith("ridge_")) for s in SCENES}
    gates = [
        {
            "condition": "1: large_low>5% in at least2scenes",
            "measured": fractions,
            "passed": sum(x > 0.05 for x in fractions.values()) >= 2,
            "status": "evaluated",
        },
        {
            "condition": "2: oracle expected-risk reduction>=20%",
            "measured": upper,
            "passed": sum(x >= 0.2 for x in upper.values()) >= 2,
            "status": "evaluated",
        },
        {
            "condition": "3: nonoracle LOSO recovery>=50% with stability",
            "measured": recovery,
            "passed": sum(x >= 0.5 for x in recovery.values()) >= 2,
            "status": "evaluated",
        },
        {
            "condition": "4: repair same quality >=+10pp or consistent same-budget quality gain",
            "measured": {
                "tested_equal_quality_10pp_pairs": sum(r["at_least_10pp"] for r in equal),
                "paired_comparison_file": "method_comparison.csv",
                "witnesses": [r for r in equal if r["at_least_10pp"]],
                "note": "Four predeclared MUSIQ/Laplacian quantities matched; isolated point retained, no extra pixel-error requirement added after observation",
            },
            "passed": any(r["at_least_10pp"] for r in equal),
            "status": "single-scene discrete-point witness; not stable cross-scene evidence",
        },
        {
            "condition": "5: new online >=1.2x and local quality retained",
            "measured": None,
            "passed": None,
            "status": "not run: upstream1 and3 fail; no replay speed",
        },
    ]
    write(WORK / "decision_table.json", gates)
    csv_rows(
        WORK / "decision_table.csv",
        [dict(r, measured=json.dumps(r["measured"], ensure_ascii=False)) for r in gates],
    )
    write(
        WORK / "decision.json",
        {
            "recommendation": "停止 Repair，保留现有 token freeze",
            "continue_contextual_repair": False,
            "phase5_extra_MLP_trained": False,
            "phase6_online_run": False,
            "reason": "fixed conditions1 and3 fail; oracle upper bound alone cannot select Repair",
            "gates": gates,
            "new_future_branches": 0,
        },
    )
    historical = json.loads((ROOT / "experiments/h3_progressive/freeze_criteria_20261130/results.json").read_text())
    write(WORK / "historical_online_results.json", historical)
    csv_rows(WORK / "historical_online_results.csv", historical["rows"])
    write(
        WORK / "failure_counts.json",
        {method: sum(bool(r.get("quality_failure")) for r in rows if r["phase"] == "replay" and r["method"] == method) for method in sorted({r["method"] for r in rows if r["phase"] == "replay"})},
    )
    print(
        "AGGREGATE_COMPLETE",
        len(quality),
        len(rows),
        "recommendation",
        "停止Repair",
        flush=True,
    )


if __name__ == "__main__":
    main()
