"""Actual same-quality comparisons at pre-frozen points; no interpolation or replay speed."""

import csv

from common import SEEDS, SPLITS, WORK, csv_rows


def main():
    rows = list(csv.DictReader((WORK / "per_prompt_results.csv").open()))
    out = []
    fails = []
    for scene in SPLITS["test"]:
        for seed in SEEDS:
            sub = [r for r in rows if r["scene"] == scene and int(r["seed"]) == seed]
            dense = next(r for r in sub if r["method"] == "dense" and r["point"] == "1")
            freeze = next(r for r in sub if r["method"] == "freeze" and r["point"] == "1")
            mq_sigma = float(dense.get("musiq_full_dense_seed_sigma_n2") or 0)
            lp_sigma = float(dense.get("laplacian_full_dense_seed_sigma_n2") or 0)
            good = []
            for row in sub:
                if not row.get("musiq_full"):
                    continue
                mq_drop = float(row["musiq_full"]) - float(dense["musiq_full"])
                lp_drop = float(row["laplacian_full"]) - float(dense["laplacian_full"])
                local_drop = float(row["musiq_local"]) - float(dense["musiq_local"])
                passed = mq_drop >= -0.5 * mq_sigma and lp_drop >= -0.5 * lp_sigma
                # Raw local score avoids treating two-seed sigma as reliable local noninferiority.
                candidate = dict(
                    scene=scene,
                    seed=seed,
                    point=row["point"],
                    method=row["method"],
                    repeats=row["repeats"],
                    request_s=row["request_mean_s"],
                    musiq_drop=mq_drop,
                    laplacian_drop=lp_drop,
                    local_musiq_drop=local_drop,
                    passes_global_half_sigma_n2=passed,
                    sigma_sample_count=2,
                    local_structure_not_certified_by_global_metrics=True,
                    classification="real inference; n2 quality sensitivity, not full noninferiority proof",
                )
                out.append(candidate)
                if passed:
                    good.append(row)
                else:
                    fails.append(candidate)
            if good:
                best = min(good, key=lambda x: float(x["request_mean_s"]))
                out.append(
                    dict(
                        scene=scene,
                        seed=seed,
                        point=best["point"],
                        method="fastest_observed_at_half_sigma_n2:" + best["method"],
                        repeats=best["repeats"],
                        request_s=best["request_mean_s"],
                        musiq_drop=float(best["musiq_full"]) - float(dense["musiq_full"]),
                        laplacian_drop=float(best["laplacian_full"]) - float(dense["laplacian_full"]),
                        local_musiq_drop=float(best["musiq_local"]) - float(dense["musiq_local"]),
                        passes_global_half_sigma_n2=True,
                        sigma_sample_count=2,
                        local_structure_not_certified_by_global_metrics=True,
                        classification="observed test comparison only; no test retuning; alternative points one repeat insufficient speed significance",
                    )
                )
    csv_rows(WORK / "quality_frontier.csv", out)
    csv_rows(WORK / "quality_failures.csv", fails)
    print("FRONTIER_DONE", len(out), flush=True)


if __name__ == "__main__":
    main()
