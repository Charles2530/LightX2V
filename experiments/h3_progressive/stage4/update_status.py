"""Append real stage-4 progress, retaining prior stage history."""

import json
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
S = WORK / "stage4"
controls = {}
for p in (S / "ctrl").glob("*/*/seed_*/metrics.json"):
    r = json.loads(p.read_text())
    controls.setdefault(r["variant"], []).append(r)
anti = list((S / "anti").glob("*/*/seed_*.json"))
text = (
    "\n## 阶段4 v3进展\n\nA为前置：补既有全集CI、防少动/模糊指标与分离对照。B/SP2与A正式计时错峰；CPU分析和网页可同时进行。训练未获门2许可，不启动。预先规则在stage4/preregister.md，写在新结果前。\n\n"
)
text += f"- 6配置×48=288段新增清晰度/运动量结果已完成{len(anti)}/288。逐帧native Laplacian/FFT，4fps真实RAFT平均幅值；warp error未冒充运动量。HHHH seed噪声底追加noise_floor.md。\n"
text += "- 既有HH对HHHH全量四项差约subject−0.35σ/background+0.29σ/MUSIQ−1.50σ/aesthetic−0.64σ。并非全部≥−1σ；HH Laplacian CI约[−1.64σ,−1.02σ]且背景一致性均值高，触发预先防模糊警示。这不等于已判人工质量，门2自动关闭条件尚不成立。\n"
text += "- 新分离对照均单卡串行、另一卡空闲；前后边界不等于连续独占。suffix噪声/audio初始化的混杂和0.97/0.99向上重噪均明确记录；不改HHHH默认。\n\n| 分离配置 | 已完成n | 边界通过 | 超时 |\n|---|---:|---:|---:|\n"
for name, rows in sorted(controls.items()):
    text += f"| {name} | {len(rows)} | {sum(r['resource']['boundary_checks_pass'] for r in rows)} | {sum(r['resource']['resource_query_timeout'] for r in rows)} |\n"
text += "\n- GSB优先审stage4/review/priority_01/index.html（HH对HHHH48对）。priority_02是BUMP010对HH备用，密钥单独stage4/review_keys，不在网页中。HTML提供匿名两播放器、B相对A的单选、CSV导出/恢复，不填虚假人工结果。\n- 当前没有人工GSB，CLAP/DeSync/身份仍缺失；决策门2不能据自动速度提前关闭路线或进入训练。\n"
gate = json.loads((S / "control_gate.json").read_text())
text += f"\n- CTRL_SUFFIX对BUMP_MATCH主体/背景非劣={gate['suffix_noninferior_both_consistency']}；sigma扫描MUSIQ不满足预定单调条件，未触发全集扩展门。完整结果见controls.md和control_gate.json。\n"
sp = json.loads((S / "sp2/report.json").read_text())
text += "\n### B：SP2通信聚合\n\nP1 seed0，2×RTX5090，每配置预热+3次完整请求；旧批次仅前后边界观察。\n\n| 配置 | 请求中位 / s |\n|---|---:|\n"
for row in sp["trials"]:
    text += f"| {row['variant']} | {row['median_wall_s']:.3f} |\n"
text += "\nP1合并路径最终AV latent与legacy逐元素一致，但更慢，保留任务内候选。五prompt SP2相对单卡HH并非逐元素一致；数值与编译限制见stage4/sp2/results.md。\n"
vae = json.loads((S / "vae/full_request_summary.json").read_text())
text += "\n### C：LightVAE核心FP8\n\nP1 seed0，各配置预热+3次完整请求；单卡/SP2独立批次、前后边界观察。\n\n| 硬件 | 配置 | 请求中位 / s |\n|---|---|---:|\n"
for row in vae["requests"]:
    text += f"| {row['hardware']} | {row['variant']} | {row['median_wall_s']:.3f} |\n"
text += "\nDiT最终AV latent相对各自baseline逐元素一致；七prompt×seed0解码RGB有差异（LPIPS约0.00034–0.00097），cr_vae_fp8_blocks默认false。完整replay、请求、失败与NVENC不可用事实见vae_breakdown.md。\n"
for report in sorted((S / "vae/stream_followup").glob("*/report.json")):
    rows = json.loads(report.read_text())
    text += f"\n### 流式解码与编码重叠：{report.parent.name}\n\n单卡RTX5090，{len(rows)}prompt×seed0，各路径预热+3次，计时范围为视频解码、uint8/D2H与x264/mux，不含DiT或audio decode。\n\n| 输入 | 帧数 | 串行中位 / s | 流式中位 / s | 浮点RGB相等 |\n|---|---:|---:|---:|---|\n"
    for row in rows:
        text += f"| {row['id']} | {row['num_frames']} | {row['median_wall_s']['serial']:.3f} | {row['median_wall_s']['stream']:.3f} | {row['equal_float']} |\n"
    text += "\n流式相对同精度串行路径比较，不能把FP8的量化差异记作消失。持续资源采样、检查结果与原始记录在stage4/vae/stream_followup，整请求收益须另测。\n"
for request_report in sorted((S / "vae").glob("stream_requests_sp1*/report.json")):
    suffix = request_report.parent.name.removeprefix("stream_requests_sp1")
    resource_path = S / f"vae/stream_followup/resource_check_requests{suffix}.json"
    resources = json.loads(resource_path.read_text()) if resource_path.exists() else {}
    accepted = resources.get("resources_clear") is True
    text += f"\n### 流式完整请求：{request_report.parent.name}\n\nP1 seed0，单卡RTX5090，各配置预热+3次完整请求。仅比较整请求wall，视频decode延迟至save。资源检查通过={accepted}。"
    if not accepted:
        text += "本批性能不采纳为正式结果，下表仅留原始记录。"
    text += "\n\n| 配置 | 请求中位 / s |\n|---|---:|\n"
    for row in json.loads(request_report.read_text()):
        text += f"| {row['variant']} | {row['median_wall_s']:.3f} |\n"
    text += "\n最终AV latent、输出AV载荷和资源验证见stage4/vae/stream_followup/results.md与原始JSON。流式仅有单卡确认，SP2与FP8叠加未测，保留任务内候选。\n"
p = WORK / "STATUS.md"
p.write_text(p.read_text().split("\n## 阶段4 v3进展")[0] + text)
print("STAGE4_STATUS", "anti", len(anti), "controls", [(k, len(v)) for k, v in controls.items()])
