"""Append/update real stage-3 progress while retaining all previous stages."""

import json
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
S = WORK / "stage3"
rows = {}
for tree in ["screen", "audio_replay", "ablations", "full"]:
    root = S / tree
    for path in root.glob("*/*/seed_*/metrics.json"):
        row = json.loads(path.read_text())
        key = tree + "/" + row["variant"]
        rows.setdefault(key, []).append(row)
text = "\n## 阶段3本轮进展\n\n"
text += "旧的“低网格低于1.6秒才测LLLH”限制不再适用。此次纳入LLLH与0.375网格，以实测速度和同速HHH/HH为对手。主线全部单卡，另一卡空闲；不同时运行SP2任务。\n\n"
text += "| 分组／配置 | 已完成正式样本 | 边界通过 | 查询超时 |\n|---|---:|---:|---:|\n"
for key, value in sorted(rows.items()):
    text += f"| {key} | {len(value)} | {sum(r['resource']['boundary_checks_pass'] for r in value)} | {sum(r['resource']['resource_query_timeout'] for r in value)} |\n"
text += (
    "\n子集为T01/T03/T04/I01/I02/F01/F05 × seed0。选出的渐进方案与HHH/HH再进入16×3全集；子集不能下等质结论。音频回放只用于诊断，未加入部署速度。缺失CLAP/DeSync/身份指标和未回收人工GSB仍不算通过。\n"
)
text += "\n全集将按最终实现重新生成所有48条，不混用迭代中源码/编译版本的screen输出；原计划的符号链接已移除，旧screen完整保留。输入仍包含筛选过的prompt/seed，选择重叠的CI限制必须披露。\n"
reg = S / "screen/hhhh_regression/metrics.json"
if reg.exists():
    text += "\n本轮HHHH代码改动后对阶段1同seed检查：`" + str(json.loads(reg.read_text()).get("latent_regression")) + "`。\n"
text += "\n训练未启动。decision.md最终结论等用户回收GSB；新功能提交cf6706b3、no-op修正f49c85ec均不含测试文件。\n"
replay = S / "audio_replay_decision.json"
if replay.exists():
    decision = json.loads(replay.read_text())
    text += f"\n回放A切换音频逐元素一致，但{decision['n_cases_over_half_sigma']}/7样本最终LUFS偏离仍超过0.5σ。B/C/D按提示词停止，未执行不算失败；高步对视频轨迹响应列为后续联合修复目标，CLAP/DeSync缺失。\n"
if (S / "rejected_fullcond_initial/reason.md").exists():
    text += "\nFULLCOND初版T2AV控制误重建RoPE，未满足no-op不变性，整批移到rejected_fullcond_initial保留且不参与补选；修复后完整重跑7条，真实T2AV控制须再次逐元素一致。一次移动前启动的重试已停止，退出记录保留。\n"
selection = S / "selection.json"
if selection.exists():
    picked = json.loads(selection.read_text())["selected_for_full"]
    text += "\n全集最终配置：" + ", ".join(picked) + "。每项48条按最终实现重新生成，配置/代码来源与选择影响保留。\n"
acceptance = S / "acceptance.json"
if acceptance.exists() and json.loads(acceptance.read_text()).get("automatic_deliverables_complete"):
    text += "\n阶段3自动交付已完成：各入选配置48样本/质量/flow、成对10k CI、类别表、音频回放诊断与两套真实盲测材料。人工GSB未回收、CLAP/DeSync/身份指标缺失；decision仅初稿，不自动启动训练。\n"
p = WORK / "STATUS.md"
s = p.read_text()
s = s.split("\n## 阶段3本轮进展")[0]
s = s.replace("低阶段约1.8秒未降到1.6秒以内，不触发追加LLLH050的条件。", "旧1.6秒限制已由阶段3提示词v2撤销，LLLH和更低网格纳入当前评测。")
p.write_text(s + text)
print("STAGE3_STATUS", [(k, len(v)) for k, v in rows.items()])
