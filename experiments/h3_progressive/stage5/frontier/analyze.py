"""Preregistered exact-grid screen and full paired frontier, with actual evidence."""

import argparse
import csv
import importlib.util
import json
import statistics
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
spec = importlib.util.spec_from_file_location("report3", WORK / "stage3/report.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)
ANTI = ["laplacian_log_mean", "fft_high_energy_ratio", "raft_mean_flow_pixels"]
PRIMARY = ["subject_consistency", "background_consistency", "musiq", "aesthetic", "laplacian_log_mean", "lufs_abs_delta"]
DIRECTION = {**report.DIRECTION, **{key: 1 for key in ANTI}, "lufs_abs_delta": -1, "lpips_deviation_from_same_seed_hhhh": -1}


def read_rows(source, quality, anti, variant):
    rows = report.records(source / variant, quality / variant)
    for row in rows:
        extra = anti / variant / row["id"] / f"seed_{row['seed']}.json"
        if extra.exists():
            row.update({k: v for k, v in json.loads(extra.read_text()).items() if k in ANTI})
    return rows


def csv_write(path, rows):
    fields = sorted({key for row in rows for key in row})
    with path.open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list)) else v for k, v in row.items()} for row in rows)


def metric_mean(rows, basemap, metric, sigma):
    values = [r[metric] for r in rows if r.get(metric) is not None and np.isfinite(r[metric])]
    differences = [r[metric] - basemap[(r["id"], r["seed"])][metric] for r in rows if r.get(metric) is not None and basemap[(r["id"], r["seed"])].get(metric) is not None and np.isfinite(r[metric])]
    return {
        "n_values": len(values),
        "n_pairs": len(differences),
        "mean_raw": statistics.mean(values) if values else None,
        "mean_delta_raw": statistics.mean(differences) if differences else None,
        "mean_delta_sigma": statistics.mean(differences) / sigma[metric] if differences and sigma.get(metric) else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--phase", choices=["screen", "full"], required=True)
    args = parser.parse_args()
    floor = json.loads((WORK / "stage1/noise_floor.json").read_text())["metrics"] + json.loads((WORK / "stage4/anti_noise.json").read_text())
    sigma = {r["metric"]: r["pooled_within_prompt_seed_std"] for r in floor}
    sigma["lufs_abs_delta"] = sigma["integrated_lufs"]
    base = report.baseline_rows()
    basemap = {(r["id"], r["seed"]): r for r in base}
    for row in base:
        row.update({k: v for k, v in json.loads((WORK / "stage4/anti/HHHH" / row["id"] / f"seed_{row['seed']}.json").read_text()).items() if k in ANTI})
        row["lufs_abs_delta"] = 0.0
    legacy = {name: read_rows(WORK / "stage3/full", WORK / "stage3/full_eval", WORK / "stage4/anti", name) for name in ["HH", "HHH"]}
    for rows in legacy.values():
        for row in rows:
            row["lufs_abs_delta"] = abs(row["integrated_lufs"] - basemap[(row["id"], row["seed"])]["integrated_lufs"]) if row.get("integrated_lufs") is not None else None
    definitions = json.loads((HERE / "variants.json").read_text())
    if args.phase == "full":
        selected = json.loads((HERE / "selection.json").read_text())["selected_for_full"]
        definitions = {name: definitions[name] for name in selected}
    data = {name: read_rows(HERE / args.phase, HERE / (args.phase + "_eval"), HERE / (args.phase + "_anti"), name) for name in definitions}
    expected = 7 if args.phase == "screen" else 48
    comparisons = []
    summaries = []
    per_sample = []
    metric_summaries = []
    timing = {}
    for name in ["HHH", "HH", *definitions]:
        rows = [json.loads(p.read_text()) for p in (HERE / "timing" / name / "T01_P1").glob("*/metrics.json") if p.parent.name != "warmup"]
        if len(rows) == 3:
            timing[name] = statistics.median(r["wall_s"] for r in rows)
    complete = {name: rows for name, rows in data.items() if len(rows) == expected and all(all(r.get(k) is not None for k in [*ANTI, *PRIMARY[:-1], "raft_warp_rgb_mae"]) for r in rows)}
    if len(complete) != len(definitions):
        raise RuntimeError(f"{args.phase} metrics incomplete: " + str({name: len(data[name]) for name in definitions if name not in complete}))
    for name, rows in complete.items():
        for row in rows:
            ref = basemap[(row["id"], row["seed"])]
            row["lufs_abs_delta"] = abs(row["integrated_lufs"] - ref["integrated_lufs"]) if row.get("integrated_lufs") is not None else None
        pairs = {(r["id"], r["seed"]) for r in rows}
        refs = [r for r in base if (r["id"], r["seed"]) in pairs]
        hh = [r for r in legacy["HH"] if (r["id"], r["seed"]) in pairs]
        metrics = {key: metric_mean(rows, basemap, key, sigma) for key in DIRECTION}
        mean = {key: stat["mean_delta_sigma"] for key, stat in metrics.items()}
        metric_summaries.extend({"variant": name, "metric": key, "direction": DIRECTION[key], **stat} for key, stat in metrics.items())
        for row in rows:
            reference = basemap[(row["id"], row["seed"])]
            sample = {"variant": name, "id": row["id"], "seed": row["seed"], "task": row["task"], "categories": row["categories"], "wall_s": row["wall_s"], "dit_s": row["dit_s"]}
            for key in DIRECTION:
                value = row.get(key)
                ref_value = reference.get(key)
                sample[key] = value
                sample[key + "_delta_sigma"] = (value - ref_value) / sigma[key] if value is not None and ref_value is not None and sigma.get(key) else None
            per_sample.append(sample)
        hhmean = {k: statistics.mean((r[k] - basemap[(r["id"], r["seed"])][k]) / sigma[k] for r in hh) for k in ["musiq", "laplacian_log_mean"]}
        ratio = timing.get(name, float("inf")) / timing.get("HHH", float("nan"))
        deficits = {
            "speed": max(0, (ratio - 0.8) / 0.8),
            "musiq": max(0, hhmean["musiq"] + 0.5 - mean["musiq"]),
            "laplacian": max(0, hhmean["laplacian_log_mean"] + 0.5 - mean["laplacian_log_mean"]),
            "subject": max(0, -1 - mean["subject_consistency"]),
            "background": max(0, -1 - mean["background_consistency"]),
        }
        summary = {
            "variant": name,
            "n_pairs": len(rows),
            "mean_wall_s": statistics.mean(r["wall_s"] for r in rows),
            "p1_median_wall_s": timing.get(name),
            "p1_ratio_vs_hhh": ratio,
            "mean_delta_sigma_vs_hhhh": mean,
            "metrics": metrics,
            "hh_subset_mean_delta_sigma": hhmean,
            "screen_deficits": deficits,
            "screen_distance": sum(deficits.values()),
            "screen_pass": all(v <= 1e-10 for v in deficits.values()),
            "boundary_pass": all(r["boundary_pass"] for r in rows),
        }
        assert summary["boundary_pass"]
        summaries.append(summary)
        for reference, references in [("HHHH", refs), *[(k, [r for r in v if (r["id"], r["seed"]) in pairs]) for k, v in legacy.items()]]:
            categories = ["all"] + sorted({c for r in rows for c in r["categories"]}) + ["t2av", "i2av", "fl2av"]
            for category in categories:
                a = [r for r in references if category == "all" or category in r["categories"] or category == r["task"]]
                b = [r for r in rows if category == "all" or category in r["categories"] or category == r["task"]]
                for key, direction in DIRECTION.items():
                    stat = report.paired.paired_summary(a, b, key, direction > 0)
                    if stat.get("n_pairs") and sigma.get(key):
                        ci = np.array(stat["ci95"]) / sigma[key]
                        oriented = ci if direction > 0 else -ci[::-1]
                        stat.update(
                            mean_delta_sigma=stat["mean_delta_candidate_minus_baseline"] / sigma[key],
                            ci95_sigma=ci.tolist(),
                            oriented_ci_sigma=oriented.tolist(),
                            noninferiority=bool(oriented[0] >= -0.5),
                        )
                    comparisons.append({"candidate": name, "reference": reference, "category": category, **stat})
    target = HERE / (args.phase + "_report")
    target.mkdir(exist_ok=True)
    (target / "summary.json").write_text(json.dumps(summaries, indent=2) + "\n")
    (target / "comparisons.json").write_text(json.dumps(comparisons, indent=2) + "\n")
    csv_write(target / "comparisons.csv", comparisons)
    csv_write(target / "per_sample_sigma.csv", per_sample)
    csv_write(target / "metric_summary.csv", metric_summaries)
    text = f"# 精确蒸馏时间步前沿：{args.phase}\n\n单卡RTX5090，n={expected}对/配置，旧FP16 LightVAE。P1速度为同批预热后3次中位；其他任务/帧数不能直接用P1耗时替代。归一化σ沿冻结HHHH prompt内seed方差。资源持续检查见各批JSON，人工GSB未回收。\n\n| 配置 | P1中位/s | 对三步比 | MUSIQ/σ | Laplacian/σ | 主体/σ | 背景/σ |\n|---|---:|---:|---:|---:|---:|---:|\n"
    for row in summaries:
        q = row["mean_delta_sigma_vs_hhhh"]
        text += f"| {row['variant']} | {row['p1_median_wall_s']:.3f} | {row['p1_ratio_vs_hhh']:.3f} | {q['musiq']:.2f} | {q['laplacian_log_mean']:.2f} | {q['subject_consistency']:.2f} | {q['background_consistency']:.2f} |\n"
    if args.phase == "screen" and len(complete) == len(definitions):
        selected = [r["variant"] for r in summaries if r["screen_pass"]]
        counterexample = not selected
        if not selected:
            selected = [min(summaries, key=lambda r: (r["screen_distance"], r["p1_median_wall_s"]))["variant"]]
        students = [row for row in summaries if row["variant"] in ["HH_a", "HH_b", "HH_c"]]
        student = min(
            students,
            key=lambda row: (
                row["screen_distance"],
                -row["mean_delta_sigma_vs_hhhh"]["musiq"] - row["mean_delta_sigma_vs_hhhh"]["laplacian_log_mean"],
                row["p1_median_wall_s"],
            ),
        )["variant"]
        result = {
            "selected_for_full": selected,
            "selected_student_for_d1_data": student,
            "counterexample_only": counterexample,
            "screen_rule": "decision_v3.md preregistered constraints",
            "n_pairs_per_variant": expected,
            "summaries": summaries,
        }
        (HERE / "selection.json").write_text(json.dumps(result, indent=2) + "\n")
        text += "\n全集入选：" + ", ".join(selected) + ("。所有配置未过子集门，按预定距离送最接近者作反例。" if counterexample else "。满足预注册子集门。") + "\n"
    if args.phase == "full":
        automatic = []
        for row in summaries:
            name = row["variant"]
            samples = complete[name]
            pairs = {(r["id"], r["seed"]) for r in samples}
            reference = [r for r in legacy["HHH"] if (r["id"], r["seed"]) in pairs]
            assert len(reference) == len(samples) == 48
            speed_ratio = statistics.mean(r["wall_s"] for r in samples) / statistics.mean(r["wall_s"] for r in reference)
            tests = [r for r in comparisons if r["candidate"] == name and r["reference"] == "HHH" and r["category"] == "all" and r["metric"] in PRIMARY]
            all_noninferior = len(tests) == len(PRIMARY) and all(r.get("n_pairs") == 48 and r.get("noninferiority") is True for r in tests)
            speed_pass = speed_ratio <= 0.8
            automatic.append(
                {
                    "variant": name,
                    "n_pairs": 48,
                    "mean_wall_s": statistics.mean(r["wall_s"] for r in samples),
                    "hhh_paired_mean_wall_s": statistics.mean(r["wall_s"] for r in reference),
                    "speed_ratio_vs_hhh": speed_ratio,
                    "speed_at_most_80_percent_hhh": speed_pass,
                    "six_primary_noninferiority": all_noninferior,
                    "primary_tests": tests,
                    "automatic_conditions_met": speed_pass and all_noninferior,
                    "human_gsb_received": False,
                    "candidate_bad_rate": None,
                    "gate3_pass": False,
                    "decision": "Await actual E-versus-HHH GSB; no formal D1 training authorized by automatic metrics.",
                }
            )
        (HERE / "automatic_gate3.json").write_text(json.dumps(automatic, indent=2) + "\n")
        text += "\n## 门3自动检查\n\n全48对均值与同48条legacy HHH比较，主要六项为主体、背景、MUSIQ、美学、Laplacian、LUFS绝对偏离，NI要求方向调整95%CI下界≥−0.5σ。GSB仍缺，最终门3保持未通过。\n\n| 配置 | 全集速度比 | ≤0.8 | 六项NI全通过 | 自动条件 | 人工GSB |\n|---|---:|---|---|---|---|\n"
        for row in automatic:
            text += (
                f"| {row['variant']} | {row['speed_ratio_vs_hhh']:.3f} | {row['speed_at_most_80_percent_hhh']} | {row['six_primary_noninferiority']} | {row['automatic_conditions_met']} | 待回收 |\n"
            )
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
    label_offsets = {
        "musiq": {"HH_a": (-38, -15), "HH_b": (10, 21), "HH_c": (-40, 13), "HHH_t": (-40, 12), "HHH_u": (-40, -14)},
        "laplacian_log_mean": {"HH_a": (-42, -4), "HH_b": (10, -18), "HH_c": (-40, 15), "HHH_t": (-52, 16), "HHH_u": (-42, -18)},
    }
    for key, ax in zip(["musiq", "laplacian_log_mean"], axes):
        for row in summaries:
            ax.scatter(row["p1_median_wall_s"], row["mean_delta_sigma_vs_hhhh"][key])
            ax.annotate(
                row["variant"],
                (row["p1_median_wall_s"], row["mean_delta_sigma_vs_hhhh"][key]),
                fontsize=8,
                xytext=label_offsets[key].get(row["variant"], (4, 5)),
                textcoords="offset points",
                arrowprops={"arrowstyle": "-", "color": "0.6", "linewidth": 0.5},
            )
        ax.set(xlabel="P1 median request / s (3 repeats)", ylabel=key + " delta / sigma")
        ax.set_title(f"{expected} prompt-seed pairs, single RTX5090", fontsize=11)
        ax.margins(x=0.12, y=0.15)
        ax.grid(alpha=0.2)
    fig.savefig(target / "frontier.png", dpi=180)
    fig.savefig(target / "frontier.svg")
    fig.savefig(target / "frontier.pdf")
    csv_write(
        target / "frontier_plot.csv",
        [
            {
                "variant": row["variant"],
                "n_pairs": row["n_pairs"],
                "p1_median_wall_s": row["p1_median_wall_s"],
                "musiq_delta_sigma": row["mean_delta_sigma_vs_hhhh"]["musiq"],
                "laplacian_delta_sigma": row["mean_delta_sigma_vs_hhhh"]["laplacian_log_mean"],
            }
            for row in summaries
        ],
    )
    plt.close(fig)
    (target / "results.md").write_text(text)
    print("ANALYZED", args.phase, len(complete), "complete variants")


if __name__ == "__main__":
    main()
