"""Apply locked gate2 and export the completed task-A evidence."""

import json
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
S = WORK / "stage4"
paired = json.loads((S / "paired_results_v2.json").read_text())
flags = json.loads((S / "anti_flags.json").read_text())
control = json.loads((S / "control_gate.json").read_text())
four = [
    r
    for r in paired
    if r["candidate"] == "HH"
    and r["reference"] == "HHHH"
    and r["category"] == "all"
    and r["metric"] in ["subject_consistency", "background_consistency", "musiq", "aesthetic"]
    and r["mode"] == "two_sided"
]
wide_ok = all(r["mean_delta_sigma"] >= -1 for r in four)
anti_ok = not next(r for r in flags if r["variant"] == "HH")["consistency_may_come_from_static_or_blur"]
confirmed = control["subset_no_positive_signal_gate"] and control.get("full_confirmation_complete", False)
close = wide_ok and anti_ok and confirmed
result = {
    "n_full_pairs": 48,
    "n_control_subset_pairs": 7,
    "HH_four_means_ge_minus_one_sigma": wide_ok,
    "HH_not_flagged_static_blur": anti_ok,
    "low_signal_no_positive_full_confirmed": confirmed,
    "route_closure_automatic": close,
    "human_gsb_received": False,
    "training_started": False,
    "training_allowed": False,
    "decision": "All automatic route-closure conditions not met; mixed evidence, user decision required. Do not declare HH quality-equivalent or train D1/D2 without actual gate reason and feasibility.",
}
(S / "decision_gate2.json").write_text(json.dumps(result, indent=2) + "\n")
s = "# 决策门2：证据与待人工结论\n\n预先规则见stage4/preregister.md。n=既有全集16prompt×3seed，单卡RTX5090生成、原前后边界检查通过；新控制7prompt×seed0单卡串行。CPU评测不替代人工。CLAP/DeSync/身份仍缺失，GSB0份，训练未启动。\n\n## 1. HH是否接近HHHH\n\n| 指标 | 平均差/σ | 95%CI/σ | ±0.5σ双侧等价 |\n|---|---:|---|---|\n"
for r in four:
    s += f"| {r['metric']} | {r['mean_delta_sigma']:.3f} | [{r['ci95_sigma'][0]:.3f},{r['ci95_sigma'][1]:.3f}] | {r['two_sided_equivalent']} |\n"
s += "\nHH四项全部≥−1σ的宽松条件=" + str(wide_ok) + "。MUSIQ约−1.50σ，不能以旧7条子集代替48条。\n"
s += "\n## 2. 少动或模糊警示\n\n"
for r in paired:
    if (
        r["candidate"] == "HH"
        and r["reference"] == "HHHH"
        and r["category"] == "all"
        and r["mode"] == "two_sided"
        and r["metric"] in ["laplacian_log_mean", "fft_high_energy_ratio", "raft_mean_flow_pixels"]
    ):
        s += f"- {r['metric']}：平均差{r['mean_delta_sigma']:.3f}σ，95%CI[{r['ci95_sigma'][0]:.3f},{r['ci95_sigma'][1]:.3f}]σ。\n"
s += "\nHH背景一致性均值较高且Laplacian清晰度CI上界低于−0.5σ，触发预先规则“一致性可能来自模糊”；不是已经证明模糊导致一致性上升。FFT/flow未触发相同阈值，必须结合原声GSB。\n"
s += "\n## 3. 低网格信号与时间表\n\n"
s += (
    "CTRL_SUFFIX对BUMP_MATCH主体/背景均非劣="
    + str(control["suffix_noninferior_both_consistency"])
    + "；扫描单调条件="
    + str({k: v["monotonic_with_tolerance"] for k, v in control["monotonic"].items()})
    + "。子集预先门="
    + str(control["subset_no_positive_signal_gate"])
    + "，全集无正贡献确认="
    + str(confirmed)
    + "。\n"
)
s += "\n噪声/audio起点不同，CTRL_SUFFIX差异不能唯一归于video x0。保留低步音频、仅video clean置零的SIGNAL_ZERO作额外控制；低通2/4测布局/运动低频信息。0.97/0.99是明确向上重噪，不是蒸馏原时间网格，曲线改善也不能排除新后缀影响。所有子集结果是探索性，不直接宣布无正贡献。\n"
s += "\n## 4. 判定与下一步\n\n"
s += ("自动关闭条件满足，可将HH列快速档候选，但仍等GSB。" if close else "自动关闭条件不满足，当前不能按门2关闭路线，也不能把HH当已确认等质快速档。已有数据为混合证据，提交用户决定。") + "\n"
s += "\n优先审 stage4/review/priority_01/index.html（HH对HHHH48对）。priority_02为BUMP010对HH的备用48对；两套完全匿名且密钥单独，单选是B相对A，可导出CSV。先收第一套，不要求一口气填96对。网页行为已自动检查，真实浏览器视觉未验收。\n"
s += "\nD1/D2未选择、未训练。若HH人工Bad>30%或低网格正贡献有更明确证据，先写训练理由，再完成2×5090可导冻结基座/FSDP前向反向与推理对齐；不因自动指标短板直接跑训练。B/C的系统优化独立评估，不能拿非等价输出当默认优化。\n"
s += "\n详细表：stage4/paired_results_v2.csv、sharpness_motion.csv、existing_analysis.md、controls.md、control_comparisons.json、bump_sweep.png。资源未知、失败/重试和源文件均保留，理论与实测分开。\n"
(WORK / "decision_v2.md").write_text(s)
print("GATE2", result)
