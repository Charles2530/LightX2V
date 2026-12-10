"""Paired gain/harm and residual-direction analysis for sameU/sameS controls."""

import argparse
import json

import numpy as np
import torch
from common import WORK, csv_rows, region_masks, write


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--freeze", action="store_true")
    p.add_argument("--screen", action="store_true")
    a = p.parse_args()
    torch.set_num_threads(8)
    params = json.loads((WORK / "pilot_parameters.json").read_text())
    levels = params["tolerances"]["3"]
    rows = []
    for path in (WORK / "pilot").glob("*/*/paired.pt"):
        scene = path.parent.parent.name
        source = path.parent.name
        t = torch.load(path, weights_only=True, map_location="cpu")
        ids = t["active_ids"]
        n = int(np.prod(t["grid"]))
        target = t["target"]
        base = t["base"]
        scale = base.norm(dim=1).median().square() / 96
        err0 = (base - target).square().mean(1) / scale
        regions = region_masks(scene, t["grid"])
        controls = json.loads((path.parent / "controls.json").read_text())
        if not len(t["context_ids"]):
            # Actual operator is a no-op without retained sources; include both seeds rather than dropping empty-S samples.
            controls += [dict(name="__empty_context__", mode=mode, group="late", beta=0.75, layers=[48, 49], source_count=0) for mode in ["B1", "B2", "B3", "B4"]]
        for item in controls:
            d = t[item["name"]] if item["name"] in t else base
            err = (d - target).square().mean(1) / scale
            change = d - base
            residual = target - base
            alignment = (change * residual).sum(1) / (change.norm(dim=1) * residual.norm(dim=1)).clamp_min(1e-8)
            for point, tol in enumerate(levels):
                bgood = err0 <= tol
                good = err <= tol
                for region, mask in regions.items():
                    m = torch.from_numpy(mask)[ids]
                    count = int(m.sum())
                    if not count:
                        continue
                    new = (~bgood) & good & m
                    harm = bgood & (~good) & m
                    net = int(new.sum() - harm.sum())
                    rows.append(
                        {
                            "scene": scene,
                            "source": source,
                            "seed": t.get("seed", 0),
                            "point": point,
                            "region": region,
                            "method": item["mode"],
                            "group": item["group"],
                            "beta": item["beta"],
                            "layers": str(item["layers"]),
                            "U_tokens": len(ids),
                            "region_U_tokens": count,
                            "S_retained": item["source_count"],
                            "new_qualified": int(new.sum()),
                            "guided_unqualified": int(harm.sum()),
                            "net_qualified": net,
                            "net_fraction_full": net / n,
                            "net_fraction_U": net / count,
                            "baseline_error": float(err0[m].mean()),
                            "guided_error": float(err[m].mean()),
                            "relative_error_gain": float(1 - err[m].mean() / err0[m].mean()),
                            "residual_alignment_cosine": float(alignment[m].mean()),
                            "tolerance": tol,
                            "classification": "paired forward intervention; oracle labels evaluation only; no speed claim",
                            "total_bias_note": "B1/B2/B3 same sum; B4 alternative source diagnostic",
                        }
                    )
    csv_rows(WORK / "pilot_metrics.csv", rows)
    if a.screen:
        assert not (WORK / "frozen_parameters.json").exists(), "Refuse reselection after parameters frozen"
        groups = {}
        for r in rows:
            if r["source"] == "native" and r["region"] == "all" and r["point"] == params["point"] and r["method"] == "B1":
                groups.setdefault((r["group"], r["beta"]), []).append(r)
        stable = [(key, vs) for key, vs in groups.items() if len(vs) == 2 and all(v["relative_error_gain"] > 0 and v["net_fraction_full"] > 0 for v in vs)]
        # Test the best actual nonzero operator even if screening gains are weak.
        # Recommendation remains separate from measurement of the experimental operator.
        pool = stable or [(key, vs) for key, vs in groups.items() if len(vs) == 2]
        key, vs = max(pool, key=lambda kv: np.mean([v["relative_error_gain"] for v in kv[1]]))
        params.update(
            guide_group=key[0],
            guide_beta=key[1],
            guide_layers={"early": [0, 1], "middle": [24, 25], "late": [48, 49]}[key[0]],
            guide_selection="training mean paired error gain; measure nonzero operator despite weak coverage",
            guide_is_fallback=False,
            guide_training_stable=bool(stable),
            enable_extra_verify=True,
        )
        write(WORK / "screened_parameters.json", params)
        print("SCREENED", key, bool(stable), flush=True)
    if a.freeze:
        assert not (WORK / "frozen_parameters.json").exists(), "Refuse overwriting frozen parameters"
        params = json.loads((WORK / "screened_parameters.json").read_text())
        cal = [r for r in rows if r["scene"] in __import__("common").SPLITS["calibration"] and r["region"] == "all" and r["point"] == params["point"] and r["method"] == "B1"]
        params["guide_calibration_samples"] = len(cal)
        params["guide_recommended"] = bool(cal and all(r["relative_error_gain"] > 0 and r["net_fraction_full"] > 0 for r in cal))
        params["frozen_utc"] = __import__("datetime").datetime.now(__import__("datetime").timezone.utc).isoformat()
        params["test_seen"] = False
        params["test_policy"] = "no parameter changes after this file"
        write(WORK / "frozen_parameters.json", params)
        print("FROZEN", params["first_method"], params["guide_beta"], params["guide_layers"], "recommended", params["guide_recommended"], flush=True)


if __name__ == "__main__":
    main()
