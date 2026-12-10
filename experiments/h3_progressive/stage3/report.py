"""Paired stage-3 screen/full tables, with sigma-normalized deltas and audio states."""

import argparse
import csv
import importlib.util
import json
import statistics
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
STAGE = WORK / "stage3"
spec = importlib.util.spec_from_file_location("paired_stats", WORK / "eval/paired_stats.py")
paired = importlib.util.module_from_spec(spec)
spec.loader.exec_module(paired)
DIRECTION = {
    "subject_consistency": 1,
    "background_consistency": 1,
    "musiq": 1,
    "aesthetic": 1,
    "raft_warp_rgb_mae": -1,
    "highpass_temporal_mad": -1,
    "first_psnr_db": 1,
    "last_psnr_db": 1,
    "first_lpips_256x448": -1,
    "last_lpips_256x448": -1,
}


def records(source, metrics):
    rows = []
    for path in source.glob("*/seed_*/metrics.json"):
        timing = json.loads(path.read_text())
        pid, seed = timing["id"], timing["seed"]
        q = metrics / "quality" / pid / f"seed_{seed}.json"
        if not q.exists():
            continue
        row = json.loads(q.read_text())
        row.update({"wall_s": timing["wall_s"], "dit_s": sum(s["dit_cuda_event_ms"] for s in timing["steps"]) / 1000, "boundary_pass": timing["resource"]["boundary_checks_pass"]})
        flow = metrics / "flow" / pid / f"seed_{seed}" / "flow.json"
        if flow.exists():
            row.update(json.loads(flow.read_text()))
        rows.append(row)
    return rows


def baseline_rows():
    result = []
    for p in (WORK / "stage1/metrics").glob("*/seed_*.json"):
        row = json.loads(p.read_text())
        t = json.loads((WORK / "stage1/baseline" / row["id"] / f"seed_{row['seed']}" / "metrics.json").read_text())
        row.update(wall_s=t["wall_s"], dit_s=sum(s["dit_cuda_event_ms"] for s in t["steps"]) / 1000, boundary_pass=t["resource"]["boundary_checks_pass"])
        f = WORK / "stage1/flow" / row["id"] / f"seed_{row['seed']}" / "flow.json"
        if f.exists():
            row.update(json.loads(f.read_text()))
        result.append(row)
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--metrics", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    base = baseline_rows()
    base_map = {(r["id"], r["seed"]): r for r in base}
    floor = json.loads((WORK / "stage1/noise_floor.json").read_text())
    sigma = {r["metric"]: r["pooled_within_prompt_seed_std"] for r in floor["metrics"]}
    all_rows = []
    summary = {}
    coupling = []
    for source in sorted(args.source.iterdir()):
        if not source.is_dir() or source.name.startswith("hhhh_"):
            continue
        rows = records(source, args.metrics / source.name)
        if not rows:
            continue
        for row in rows:
            row["variant"] = source.name
            reference = base_map[(row["id"], row["seed"])]
            row["lufs_abs_delta"] = abs(row["integrated_lufs"] - reference["integrated_lufs"]) if row.get("integrated_lufs") is not None and reference.get("integrated_lufs") is not None else None
            row["true_peak_abs_delta"] = abs(row["true_peak_4x_dbtp"] - reference["true_peak_4x_dbtp"])
            for metric in list(DIRECTION) + ["integrated_lufs", "true_peak_4x_dbtp"]:
                if row.get(metric) is not None and reference.get(metric) is not None and sigma.get(metric):
                    row[metric + "_delta_sigma"] = (row[metric] - reference[metric]) / sigma[metric]
            timing = json.loads((source / row["id"] / f"seed_{row['seed']}" / "metrics.json").read_text())
            coupling.extend({"variant": source.name, "id": row["id"], "seed": row["seed"], **state} for state in timing["audio_coupling"])
        relevant = [base_map[(r["id"], r["seed"])] for r in rows]
        if not all(r["boundary_pass"] for r in rows):
            raise RuntimeError(f"{source.name}: boundary-incomplete latency must be rerun or explicitly excluded before aggregate speed reporting")
        comparisons = {}
        for metric, direction in DIRECTION.items():
            stat = paired.paired_summary(relevant, rows, metric, direction == 1)
            std = sigma.get(metric)
            if std and stat.get("n_pairs"):
                stat["delta_sigma"] = stat["mean_delta_candidate_minus_baseline"] / std
                stat["ci95_sigma"] = [x / std for x in stat["ci95"]]
                stat["equivalent_hhhh"] = stat["ci95"][0] >= -0.5 * std and stat["ci95"][1] <= 0.5 * std
            comparisons[metric] = stat
        summary[source.name] = {
            "n": len(rows),
            "n_prompts": len({r["id"] for r in rows}),
            "mean_wall_s": statistics.mean(r["wall_s"] for r in rows),
            "median_wall_s": statistics.median(r["wall_s"] for r in rows),
            "wall_values": [{"id": r["id"], "seed": r["seed"], "wall_s": r["wall_s"], "dit_s": r["dit_s"]} for r in rows],
            "mean_dit_s": statistics.mean(r["dit_s"] for r in rows),
            "baseline_mean_wall_s": statistics.mean(r["wall_s"] for r in relevant),
            "boundary_pass": sum(r["boundary_pass"] for r in rows),
            "n_lufs_pairs": sum(r["lufs_abs_delta"] is not None for r in rows),
            "abs_lufs_delta_mean": statistics.mean(r["lufs_abs_delta"] for r in rows if r["lufs_abs_delta"] is not None) if any(r["lufs_abs_delta"] is not None for r in rows) else None,
            "paired_vs_hhhh": comparisons,
        }
        all_rows.extend(rows)
    (args.output / "paired_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    (args.output / "per_sample.json").write_text(json.dumps(all_rows, ensure_ascii=False, indent=2) + "\n")
    (args.output / "audio_states.json").write_text(json.dumps(coupling, indent=2) + "\n")
    fields = (
        ["variant", "id", "seed", "task", "wall_s", "dit_s", "boundary_pass"]
        + [m + "_delta_sigma" for m in list(DIRECTION) + ["integrated_lufs", "true_peak_4x_dbtp"]]
        + ["lufs_abs_delta", "lpips_deviation_from_same_seed_hhhh"]
    )
    with (args.output / "per_sample_sigma.csv").open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        w.writerows(all_rows)
    s = "# 阶段3自动对照\n\n单卡RTX5090，另一卡空闲；每配置按实际n报告，正式请求前同形状完整预热。仅请求边界资源观察，不能推断连续独占。各配置继承冻结eval_set，缺失CLAP/DeSync/身份指标不算通过。\n\n| 配置 | n prompt×seed | 请求均值 / s | DiT / s | 对HHHH请求加速 | 边界通过 | LUFS绝对差均值 / LU |\n|---|---|---:|---:|---:|---|---:|\n"
    for name, r in summary.items():
        s += f"| {name} | {r['n_prompts']}×{r['n'] // r['n_prompts']} | {r['mean_wall_s']:.3f} | {r['mean_dit_s']:.3f} | {r['baseline_mean_wall_s'] / r['mean_wall_s']:.2f}× | {r['boundary_pass']}/{r['n']} | {r['abs_lufs_delta_mean']:.3f} |\n"
    s += "\nLUFS有效配对数：" + "; ".join(f"{name} {row['n_lufs_pairs']}/{row['n']}" for name, row in summary.items()) + "。无定义的响度不按0处理。\n"
    s += "\n各指标成对差值、10k bootstrap CI与σ单位结果见paired_summary.json，每样本σ差见per_sample_sigma.csv。速度档内筛选必须同时看端点、音频、成像与一致性，不用一个综合分数代替。子集筛选不可作为全集结论。\n"
    (args.output / "results.md").write_text(s)
    print("STAGE3_REPORT", [(k, v["n"]) for k, v in summary.items()])


if __name__ == "__main__":
    main()
