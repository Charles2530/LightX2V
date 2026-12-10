"""Full existing paired CI, category tables and anti-blur/no-motion diagnostics."""

import csv
import importlib.util
import json
from pathlib import Path

import numpy as np

WORK = Path(__file__).resolve().parents[1]
S = WORK / "stage4"
spec = importlib.util.spec_from_file_location("stage3_report", WORK / "stage3/report.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
ANTI = ["laplacian_log_mean", "fft_high_energy_ratio", "raft_mean_flow_pixels"]
DIRECTION = {
    **module.DIRECTION,
    "lufs_abs_delta": -1,
    "true_peak_abs_delta": -1,
    "integrated_lufs": None,
    "true_peak_4x_dbtp": None,
    "lpips_deviation_from_same_seed_hhhh": -1,
    "clap_similarity": 1,
    "desync": -1,
    "face_identity_cosine": 1,
    **{k: 1 for k in ANTI},
}


def main():
    data = {"HHHH": module.baseline_rows()}
    for variant in ["HHH", "HH", "LLHH050", "LLHH050_BUMP010", "LLLH050"]:
        data[variant] = module.records(WORK / "stage3/full" / variant, WORK / "stage3/full_eval" / variant)
    base = {(r["id"], r["seed"]): r for r in data["HHHH"]}
    anti_rows = []
    for variant, rows in data.items():
        if len(rows) != 48:
            raise ValueError((variant, len(rows)))
        for row in rows:
            ref = base[(row["id"], row["seed"])]
            row["lufs_abs_delta"] = abs(row["integrated_lufs"] - ref["integrated_lufs"]) if row.get("integrated_lufs") is not None and ref.get("integrated_lufs") is not None else None
            row["true_peak_abs_delta"] = abs(row["true_peak_4x_dbtp"] - ref["true_peak_4x_dbtp"])
            path = S / "anti" / variant / row["id"] / f"seed_{row['seed']}.json"
            if path.exists():
                anti = json.loads(path.read_text())
                row.update({k: anti[k] for k in ANTI})
                anti_rows.append(anti)
    noise = json.loads((WORK / "stage1/noise_floor.json").read_text())
    sigma = {r["metric"]: r["pooled_within_prompt_seed_std"] for r in noise["metrics"]}
    sigma["lufs_abs_delta"] = sigma["integrated_lufs"]
    sigma["true_peak_abs_delta"] = sigma["true_peak_4x_dbtp"]
    anti_noise = []
    if len(anti_rows) == 288:
        anti_noise = [module.paired.noise_floor(data["HHHH"], key) for key in ANTI]
        sigma.update({r["metric"]: r["pooled_within_prompt_seed_std"] for r in anti_noise})
        (S / "anti_noise.json").write_text(json.dumps(anti_noise, indent=2) + "\n")
        original = (WORK / "noise_floor.md").read_text().split("\n## 阶段4清晰度与运动量噪声底")[0]
        text = "\n## 阶段4清晰度与运动量噪声底\n\nn=16prompt×3seed，HHHH真实视频，CPU计算；原始推理单卡RTX5090且48次前后边界检查通过。统计仍为prompt内seed样本方差的均值开根号。\n\n| 指标 | prompt数 | seed标准差 | 等价半宽±0.5σ |\n|---|---:|---:|---:|\n"
        for r in anti_noise:
            text += f"| {r['metric']} | {r['n_complete_prompts']} | {r['pooled_within_prompt_seed_std']:.8f} | {r['equivalence_half_width']:.8f} |\n"
        (WORK / "noise_floor.md").write_text(original + text)
    pairs = [("HH", "HHHH", "two_sided"), ("LLHH050_BUMP010", "HH", "noninferiority"), ("LLHH050", "HH", "noninferiority")]
    pairs += [(v, "HHHH", "anti_diagnostic") for v in ["HHH", "HH", "LLHH050", "LLHH050_BUMP010", "LLLH050"]]
    output = []
    for candidate, reference, mode in pairs:
        for category in ["all"] + sorted({c for r in data[candidate] for c in r["categories"]}) + ["t2av", "i2av", "fl2av"]:
            a = [r for r in data[reference] if category == "all" or category in r["categories"] or category == r["task"]]
            b = [r for r in data[candidate] if category == "all" or category in r["categories"] or category == r["task"]]
            keys = ANTI if mode == "anti_diagnostic" else list(DIRECTION)
            for metric in keys:
                direction = DIRECTION[metric]
                stat = module.paired.paired_summary(a, b, metric, direction is None or direction > 0)
                row = {
                    "candidate": candidate,
                    "reference": reference,
                    "category": category,
                    "mode": mode,
                    "direction": direction,
                    "hardware": "single RTX5090 generation; CPU metrics",
                    "boundary_protocol": "before/after only",
                    **stat,
                }
                std = sigma.get(metric)
                if std and stat.get("n_pairs"):
                    row["mean_delta_sigma"] = stat["mean_delta_candidate_minus_baseline"] / std
                    row["ci95_sigma"] = [x / std for x in stat["ci95"]]
                    row["two_sided_equivalent"] = stat["ci95"][0] >= -0.5 * std and stat["ci95"][1] <= 0.5 * std
                    if direction is not None:
                        ci = stat["ci95"] if direction > 0 else [-stat["ci95"][1], -stat["ci95"][0]]
                        row["oriented_ci_sigma"] = [x / std for x in ci]
                        row["noninferiority"] = ci[0] >= -0.5 * std
                if direction is None:
                    row["win_rate"] = None
                    row["note"] = "Raw loudness/peak has no higher-is-better quality direction."
                output.append(row)
    (S / "paired_results_v2.json").write_text(json.dumps(output, ensure_ascii=False, indent=2) + "\n")

    def csv_write(path, rows):
        fields = sorted({k for r in rows for k in r})
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=fields)
            writer.writeheader()
            writer.writerows({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in r.items()} for r in rows)

    csv_write(S / "paired_results_v2.csv", output)
    csv_write(S / "sharpness_motion.csv", anti_rows)
    flags = []
    for variant in ["HHH", "HH", "LLHH050", "LLHH050_BUMP010", "LLLH050"]:
        a = data["HHHH"]
        b = data[variant]
        higher = any(np.mean([r[key] for r in b]) > np.mean([r[key] for r in a]) for key in ["subject_consistency", "background_consistency"])
        low = []
        for key in ANTI:
            stat = next((r for r in output if r["candidate"] == variant and r["reference"] == "HHHH" and r["category"] == "all" and r["metric"] == key), None)
            if stat and stat.get("ci95_sigma", [0, 0])[1] < -0.5:
                low.append(key)
        flags.append(
            {
                "variant": variant,
                "consistency_mean_higher": higher,
                "significantly_lower_sharpness_motion": low,
                "consistency_may_come_from_static_or_blur": higher and bool(low),
                "anti_metrics_complete": len(anti_rows) == 288,
            }
        )
    (S / "anti_flags.json").write_text(json.dumps(flags, indent=2) + "\n")
    text = "# 全集补分析与防少动/模糊检查\n\n单卡RTX5090既有6组各16prompt×3seed，原生成前后边界检查通过，CPU指标。bootstrap10k配对；同prompt多seed相关及筛选重用仍有限制。\n\n| 候选 | 参考 | 指标 | n | 平均差/σ | 95%CI/σ | 双侧等价 | 非劣 |\n|---|---|---|---:|---:|---|---|---|\n"
    for r in output:
        if r["category"] != "all" or not r.get("n_pairs"):
            continue
        ci = r.get("ci95_sigma")
        text += (
            f"| {r['candidate']} | {r['reference']} | {r['metric']} | {r['n_pairs']} | "
            + (f"{r['mean_delta_sigma']:.3f} | [{ci[0]:.3f},{ci[1]:.3f}]" if ci else "未定义σ | 见JSON原单位")
            + f" | {r.get('two_sided_equivalent', '未验证')} | {r.get('noninferiority', '未验证')} |\n"
        )
    text += "\n## 防少动/模糊标记\n\n" + json.dumps(flags, ensure_ascii=False, indent=2) + "\n\n标记仅为代理警示，不证明作弊或质量因果；没有GSB不能宣布HH胜出。完整类别表见CSV。\n"
    (S / "existing_analysis.md").write_text(text)
    print("ANALYZED_EXISTING", len(output), "anti rows", len(anti_rows))


if __name__ == "__main__":
    main()
