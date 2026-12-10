"""Full-set category/paired CI and provisional gate, awaiting human GSB."""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

WORK = Path(__file__).resolve().parents[1]
S = WORK / "stage3"
spec = importlib.util.spec_from_file_location("stage3_report", S / "report.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)
DIRECTION = {**report.DIRECTION, "wall_s": -1, "dit_s": -1, "lufs_abs_delta": -1, "true_peak_abs_delta": -1, "lpips_deviation_from_same_seed_hhhh": -1}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, default=S / "full")
    p.add_argument("--metrics", type=Path, default=S / "full_eval")
    args = p.parse_args()
    definitions = json.loads((S / "selection.json").read_text())
    names = definitions["selected_for_full"]
    base = report.baseline_rows()
    baseline = {(r["id"], r["seed"]): r for r in base}
    data = {"HHHH": base}
    for name in names:
        rows = report.records(args.source / name, args.metrics / name)
        for row in rows:
            ref = baseline[(row["id"], row["seed"])]
            row["lufs_abs_delta"] = abs(row["integrated_lufs"] - ref["integrated_lufs"]) if row.get("integrated_lufs") is not None and ref.get("integrated_lufs") is not None else None
            row["true_peak_abs_delta"] = abs(row["true_peak_4x_dbtp"] - ref["true_peak_4x_dbtp"])
        if len(rows) != 48:
            raise RuntimeError(f"{name} only {len(rows)}/48 automatic rows")
        data[name] = rows
    for row in base:
        row.update(lufs_abs_delta=0.0, true_peak_abs_delta=0.0)
    noise = json.loads((WORK / "stage1/noise_floor.json").read_text())
    sigma = {r["metric"]: r["pooled_within_prompt_seed_std"] for r in noise["metrics"]}
    sigma["lufs_abs_delta"] = sigma["integrated_lufs"]
    sigma["true_peak_abs_delta"] = sigma["true_peak_4x_dbtp"]
    comparisons = []
    category_rows = []
    progressive = [name for name in names if name not in ["HHH", "HH"]]
    for name in progressive:
        rival = "HH" if name.startswith("LLLH") else "HHH"
        for opponent in ["HHHH", rival]:
            for metric, sign in DIRECTION.items():
                stats = report.paired.paired_summary(data[opponent], data[name], metric, sign > 0)
                std = sigma.get(metric)
                if stats.get("n_pairs") and std:
                    oriented = stats["ci95"] if sign > 0 else [-stats["ci95"][1], -stats["ci95"][0]]
                    stats["direction_adjusted_ci_sigma"] = [x / std for x in oriented]
                    stats["noninferiority_automatic"] = oriented[0] >= -0.5 * std
                    stats["two_sided_equivalent"] = stats["ci95"][0] >= -0.5 * std and stats["ci95"][1] <= 0.5 * std
                comparisons.append({"variant": name, "opponent": opponent, **stats})
            categories = sorted({c for r in data[name] for c in r["categories"]}) + ["t2av", "i2av", "fl2av"]
            for category in categories:
                rows = [r for r in data[name] if category in r["categories"] or r["task"] == category]
                ref = [r for r in data[opponent] if (r["id"], r["seed"]) in {(x["id"], x["seed"]) for x in rows}]
                for metric, sign in DIRECTION.items():
                    stat = report.paired.paired_summary(ref, rows, metric, sign > 0)
                    std = sigma.get(metric)
                    if stat.get("n_pairs") and std:
                        stat["oriented_delta_sigma"] = stat["mean_delta_candidate_minus_baseline"] * sign / std
                    category_rows.append({"variant": name, "opponent": opponent, "category": category, **stat})
    (S / "full_comparisons.json").write_text(json.dumps(comparisons, ensure_ascii=False, indent=2) + "\n")
    (S / "category_comparisons.json").write_text(json.dumps(category_rows, ensure_ascii=False, indent=2) + "\n")
    s = "# 决策门初稿\n\n结论待用户回收GSB后定稿。以下仅自动指标与速度证据，不能代替盲测、CLAP/DeSync或身份验收。单卡RTX5090，冻结16 prompt×3 seed，n=48。所有采样资源状态见各variant表；边界检查不等于连续独占。筛选的7条样本被重用到全集，CI存在选择影响；按(prompt,seed)重采样并不保证同prompt各seed独立。\n\n"
    s += "| 渐进方案 | 步数对手 | 平均请求加速 | 自动非劣指标通过/可判断 | GSB | 状态 |\n|---|---|---:|---|---|---|\n"
    for name in progressive:
        rival = "HH" if name.startswith("LLLH") else "HHH"
        a = np.mean([r["wall_s"] for r in data[name]])
        b = np.mean([r["wall_s"] for r in data[rival]])
        check = [r for r in comparisons if r["variant"] == name and r["opponent"] == rival and "noninferiority_automatic" in r and r["metric"] != "lpips_deviation_from_same_seed_hhhh"]
        definite_bad = [r for r in check if r.get("direction_adjusted_ci_sigma", [0, 0])[1] < -0.5]
        if b < a:
            status = "速度门槛未达标，待人工"
        elif all(r["noninferiority_automatic"] for r in check):
            status = "自动项支持；GSB/缺失项待验证"
        elif len(definite_bad) >= 3:
            status = "多项明确劣化，自动证据倾向不通过"
        elif definite_bad:
            status = "部分通过候选；待GSB及问题定位"
        else:
            status = "区间不确定，不能判通过"
        s += f"| {name} | {rival} | {b / a:.3f}× | {sum(r['noninferiority_automatic'] for r in check)}/{len(check)} | 待回收 | {status} |\n"
    s += "\n## 指标成对CI\n\n每行n以实际共同样本数为准，bootstrap10,000次；表内保留原单位候选−对手差值；自动判断另按指标方向转换为负差更差，方向调整CI在JSON中。±0.5σ来自阶段1within-prompt seed噪声底，不来自本轮候选方差。\n\n| 方案 | 对手 | 指标 | n | 成对差值 | 95% CI | 非劣 |\n|---|---|---|---:|---:|---|---|\n"
    for r in comparisons:
        if not r.get("n_pairs"):
            continue
        s += f"| {r['variant']} | {r['opponent']} | {r['metric']} | {r['n_pairs']} | {r['mean_delta_candidate_minus_baseline']:.6f} | [{r['ci95'][0]:.6f},{r['ci95'][1]:.6f}] | {r.get('noninferiority_automatic', '未定义等价阈值')} |\n"
    s += "\n## 最差类别与修复目标\n\n"
    for name in progressive:
        rival = "HH" if name.startswith("LLLH") else "HHH"
        c = [r for r in category_rows if r["variant"] == name and r["opponent"] == rival and r.get("oriented_delta_sigma") is not None]
        c.sort(key=lambda r: r["oriented_delta_sigma"])
        s += "- " + name + " 对 " + rival + " 的最差类别／指标：" + "; ".join(f"{r['category']}/{r['metric']} {r['oriented_delta_sigma']:.2f}σ" for r in c[:5]) + "。\n"
    s += "\n训练未启动。自动速度占优但有问题也只能列“部分通过候选”，不在GSB或缺失项未回收时声称最终通过。若同速下普遍更差，免训练路线记不通过；训练是否继续交由用户决定。人工表将B相对A评G/S/B，解盲后再换算候选Bad率。\n"
    categories_md = "# 按类别与任务的成对结果\n\n单卡RTX5090，全集16×3；每行n是该类别可配对样本数。方向调整σ差为正更好、负更差。种子/筛选复用解释限制同decision.md；人工GSB与缺失指标未验证。\n\n| 方案 | 对手 | 类别/任务 | 指标 | n | 原单位差 | 95% CI | 方向调整差 / σ |\n|---|---|---|---|---:|---:|---|---:|\n"
    for row in category_rows:
        if not row.get("n_pairs"):
            continue
        standardized = row.get("oriented_delta_sigma")
        categories_md += (
            f"| {row['variant']} | {row['opponent']} | {row['category']} | {row['metric']} | {row['n_pairs']} | {row['mean_delta_candidate_minus_baseline']:.6f} | [{row['ci95'][0]:.6f},{row['ci95'][1]:.6f}] | "
            + (f"{standardized:.3f}" if standardized is not None else "未定义")
            + " |\n"
        )
    (S / "category_results.md").write_text(categories_md)
    speed_lines = "# 分类别速度\n\n单卡RTX5090、16prompt×3seed；每行n为该类实际样本数，平均请求包括编码、DiT、VAE和保存，预热/加载除外。资源仅边界协议。\n\n| 方案 | 类别/任务 | n | 请求均值 / s | DiT均值 / s |\n|---|---|---:|---:|---:|\n"
    for variant, values in data.items():
        for category in sorted({c for r in values for c in r["categories"]}) + ["t2av", "i2av", "fl2av"]:
            chosen = [r for r in values if category in r["categories"] or category == r["task"]]
            speed_lines += f"| {variant} | {category} | {len(chosen)} | {np.mean([r['wall_s'] for r in chosen]):.3f} | {np.mean([r['dit_s'] for r in chosen]):.3f} |\n"
    (S / "category_speed.md").write_text(speed_lines)
    (WORK / "decision.md").write_text(s)
    print("Decision draft written; GSB pending")


if __name__ == "__main__":
    main()
