"""Predeclared diagnostic stop rule: replay is not a deployment repair."""

import json
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
S = WORK / "stage3"
selection = json.loads((S / "selection.json").read_text())
base_name = selection["selected_for_full"][0]
name = base_name + "_REPLAY"
metrics = S / "audio_replay_eval" / name / "quality"
paths = list(metrics.glob("*/seed_0.json"))
if len(paths) != 7:
    raise RuntimeError("Need all seven replay diagnostics")
noise = json.loads((WORK / "stage1/noise_floor.json").read_text())
sigma = next(r["pooled_within_prompt_seed_std"] for r in noise["metrics"] if r["metric"] == "integrated_lufs")
rows = []
for p in paths:
    q = json.loads(p.read_text())
    t = json.loads((S / "audio_replay" / name / q["id"] / "seed_0/metrics.json").read_text())
    b = json.loads((WORK / "stage1/metrics" / q["id"] / "seed_0.json").read_text())
    switch = json.loads((S / "audio_replay" / name / "config.json").read_text())["changing_resolution_steps"][0]
    state = t["audio_coupling"][switch]
    final = t["audio_coupling"][-1]
    if state["rms_difference"] != 0:
        raise RuntimeError("Replay failed to restore exact teacher audio at switch")
    delta = q["integrated_lufs"] - b["integrated_lufs"] if q.get("integrated_lufs") is not None and b.get("integrated_lufs") is not None else None
    rows.append(
        {
            "id": q["id"],
            "seed": 0,
            "switch_audio_rms_diff": state["rms_difference"],
            "final_cosine": final["cosine"],
            "final_rms_diff": final["rms_difference"],
            "lufs_delta": delta,
            "abs_lufs_sigma": abs(delta) / sigma if delta is not None else None,
        }
    )
not_restored = [r for r in rows if r["abs_lufs_sigma"] is not None and r["abs_lufs_sigma"] > 0.5]
stop = bool(not_restored)
result = {
    "n": 7,
    "base_variant": base_name,
    "variant": name,
    "rows": rows,
    "half_sigma_lufs": sigma * 0.5,
    "n_cases_over_half_sigma": len(not_restored),
    "skip_B_C_D": stop,
    "interpretation": "Replay is exact at the switch; any later state difference is produced by high-grid inference conditioned on a different video trajectory. Loudness departure is not semantic audio or AV-sync quality. If >=1 case still exceeds half-seed-sigma, the claim that low-step audio updates alone explain all observed loudness changes is not supported. This is a subset diagnostic, not a universal causal estimate.",
    "missing": ["CLAP", "DeSync", "human GSB"],
}
(S / "audio_replay_decision.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
s = "\n## 回放A实际结果与停止条件\n\n单卡RTX5090，n=7 prompt×seed0，正式请求资源边界见原始记录。回放在切换处必须使音频状态与HHHH逐元素一致；只要仍有样本LUFS偏离超过0.5σ，就不能把全部响度变化归因于低步音频更新。这个停止条件在回放指标读出前固定，避免看结果改门槛。\n\n| 场景 | 切换音频RMS差 | 最终余弦 | LUFS差 | 绝对σ |\n|---|---:|---:|---:|---:|\n"
for r in rows:
    s += f"| {r['id']} | {r['switch_audio_rms_diff']:.6f} | {r['final_cosine']:.6f} | {r['lufs_delta']:.3f} | {r['abs_lufs_sigma']:.3f} |\n"
s += (
    f"\n仍超过0.5σ的样本数 {len(not_restored)}/7。"
    + ("按提示词停止B/C/D；高步对改变后视频状态的响应也影响音频，列为后续联合修复目标。" if stop else "响度统计未触发停止条件，但语义音质与同步仍未验证；B/C/D是否进一步实现以可用后端与后续实测为准。")
    + "\n"
)
p = WORK / "audio_coupling.md"
text = p.read_text() if p.exists() else "# 音频耦合诊断\n"
text = text.split("\n## 回放A实际结果与停止条件")[0]
p.write_text(text + s)
print("REPLAY_STOP", stop, "unrestored", len(not_restored))
