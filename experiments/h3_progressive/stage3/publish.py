"""Build compact Feishu updates from completed stage-3 tables and real MP4s."""

import argparse
import json
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
S = WORK / "stage3"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("phase", choices=["screen", "replay", "full", "ablations"])
    args = p.parse_args()
    name = {"screen": "screen", "replay": "audio_replay", "full": "full", "ablations": "ablations"}[args.phase]
    tree = S / name
    report = S / (name + "_report")
    summary_path = report / "paired_summary.json"
    if not summary_path.exists():
        raise FileNotFoundError(summary_path)
    summary = json.loads(summary_path.read_text())
    s = "#### " + {"screen": "七场景候选筛选", "replay": "音频回放定位", "full": "冻结全集对照", "ablations": "视频侧单项消融"}[args.phase] + "\n\n"
    s += "- 单卡RTX5090，另一卡空闲；使用同形状完整预热、请求内CUDA event。资源只在前后边界观察，超时与竞争分开。n以表内实际完成的prompt×seed报告，解码成功不等于质量通过。\n"
    s += "- 缺失CLAP／DeSync／身份指标仍为未验证。下方原声MP4直接嵌入单元格；完整各seed产物和盲测材料在本地stage3目录。\n\n"
    if args.phase == "replay":
        s += "- 回放A需要先运行HHHH并读取教师轨迹；表中请求/DiT仅是诊断流程的当前请求部分，未计教师成本，不是可部署加速。切换音频完全一致但仍有3/7样本最终LUFS超过0.5σ，按预定停止规则不继续B/C/D；不等于语义音质或同步已验证。\n\n"
    s += "| 配置 | n | 请求均值 / s | DiT / s | 边界通过 | 对HHHH加速 | LUFS绝对偏离均值 |\n|---|---|---:|---:|---|---:|---:|\n"
    for variant, r in summary.items():
        s += f"| {variant} | {r['n_prompts']}×{r['n'] // r['n_prompts']} | {r['mean_wall_s']:.3f} | {r['mean_dit_s']:.3f} | {r['boundary_pass']}/{r['n']} | {r['baseline_mean_wall_s'] / r['mean_wall_s']:.2f}× | {r['abs_lufs_delta_mean']:.3f} |\n"
    s += "\n| 配置 | 主体一致性差 / σ | 背景一致性差 / σ | MUSIQ差 / σ | 美学差 / σ |\n|---|---:|---:|---:|---:|\n"
    for variant, r in summary.items():
        values = [r["paired_vs_hhhh"][k].get("delta_sigma") for k in ["subject_consistency", "background_consistency", "musiq", "aesthetic"]]
        s += f"| {variant} | " + " | ".join("缺失" if v is None else f"{v:.3f}" for v in values) + " |\n"
    s += "\n- 标准化差使用阶段1prompt内seed标准差。这里四个指标越高越好，但不单靠均值判断等质；成对10k bootstrap CI见本地结果。子集筛选与全集复用存在选择影响，最终等质门槛仍待GSB回收。\n\n"
    s += "| 配置 | P1完整原声 | 说话人脸完整原声 | 首尾帧拍手完整原声 |\n|---|---|---|---|\n"
    for variant in summary:
        cells = []
        for pid in ["T01_P1", "T03_FACE", "F01_CLAP"]:
            video = tree / variant / pid / "seed_0/video.mp4"
            cells.append(f"![{variant} {pid}]({video.relative_to(S)})" if video.exists() else "未生成")
        s += "| " + variant + " | " + " | ".join(cells) + " |\n"
    s += "\n- 本地证据：`stage3/" + name + "_report/per_sample_sigma.csv`、`paired_summary.json`、`audio_states.json`。每个配置实际sigma、随机种子、来源和日志均保留；不是额外蒸馏模型。\n"
    (S / ("feishu_" + args.phase + "_results.md")).write_text(s)
    print("PUBLISH_DRAFT", args.phase, len(summary))


if __name__ == "__main__":
    main()
