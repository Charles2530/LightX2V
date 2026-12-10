"""Audio latent localization and paired loudness departures from frozen HHHH."""

import argparse
import json
import statistics
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--metrics", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    noise = json.loads((WORK / "stage1/noise_floor.json").read_text())
    sigma = next(r["pooled_within_prompt_seed_std"] for r in noise["metrics"] if r["metric"] == "integrated_lufs")
    rows = []
    for path in args.source.glob("*/*/seed_*/metrics.json"):
        t = json.loads(path.read_text())
        q = args.metrics / t["variant"] / "quality" / t["id"] / f"seed_{t['seed']}.json"
        b = WORK / "stage1/metrics" / t["id"] / f"seed_{t['seed']}.json"
        if not q.exists():
            continue
        quality = json.loads(q.read_text())
        baseline = json.loads(b.read_text())
        delta = quality["integrated_lufs"] - baseline["integrated_lufs"] if quality.get("integrated_lufs") is not None and baseline.get("integrated_lufs") is not None else None
        rows.append({"variant": t["variant"], "id": t["id"], "seed": t["seed"], "lufs_delta": delta, "lufs_delta_sigma": delta / sigma if delta is not None else None, "states": t["audio_coupling"]})
    grouped = {}
    for row in rows:
        grouped.setdefault(row["variant"], []).append(row)
    s = (
        "# 音频耦合诊断\n\n单卡RTX5090，边界资源协议；表中n为实际prompt×seed配对数。LUFS差/σ使用阶段1的within-prompt seed σ="
        + f"{sigma:.6f}"
        + " LU。响度偏离不等同于语音内容、音质或同步错误；CLAP/DeSync缺失，不能称完全修复。\n\n| 配置 | n | LUFS绝对偏离均值 | 平均绝对σ | 最大绝对σ |\n|---|---:|---:|---:|---:|\n"
    )
    for name, items in sorted(grouped.items()):
        v = [abs(r["lufs_delta"]) for r in items if r["lufs_delta"] is not None]
        if v:
            s += f"| {name} | {len(items)} | {statistics.mean(v):.3f} | {statistics.mean(v) / sigma:.3f} | {max(v) / sigma:.3f} |\n"
    s += "\n## 逐步状态\n\n| 配置 | state index（0为初始） | n | 与HHHH余弦均值 | RMS比例均值 | RMS差均值 |\n|---|---:|---:|---:|---:|---:|\n"
    for name, items in sorted(grouped.items()):
        by = {}
        for item in items:
            for state in item["states"]:
                by.setdefault(state["state_index"], []).append(state)
        for index, states in sorted(by.items()):
            s += f"| {name} | {index} | {len(states)} | {statistics.mean(r['cosine'] for r in states):.6f} | {statistics.mean(r['rms_ratio'] for r in states):.4f} | {statistics.mean(r['rms_difference'] for r in states):.6f} |\n"
    s += "\n四步渐进与HHHH按同一状态索引对齐；HHH/HH时间表不同，采用最近σ的参考索引，只作定位，不冒充同轨迹比较。低步后的状态即下一次前向前保存的音频，最后一项为最终clean音频。\n\n## 回放诊断的解释边界\n\n回放A在每个低步结束后替换为HHHH的对应音频状态，视觉轨迹不回放。若切换时音频完全相同但最终LUFS仍偏离，说明高步对低网格视频状态的响应也参与了偏离，不能把问题全归给低步音频更新。A需要额外教师成本，不能部署。是否执行B/C/D以实际回放结果为准；未执行不记为失败。\n"
    args.output.mkdir(parents=True, exist_ok=True)
    (args.output / "audio_rows.json").write_text(json.dumps(rows, indent=2) + "\n")
    (WORK / "audio_coupling.md").write_text(s)
    print("Audio pairs", len(rows))


if __name__ == "__main__":
    main()
