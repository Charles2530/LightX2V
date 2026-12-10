"""Concise A/B/C results with actual n, resource scope and original media."""

import json
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
S = WORK / "stage4"
paired = json.loads((S / "paired_results_v2.json").read_text())
controls = json.loads((S / "control_gate.json").read_text())
sp = json.loads((S / "sp2/report.json").read_text())
vae = json.loads((S / "vae/full_request_summary.json").read_text())
text = "### 阶段4：门2与正交系统试验\n\n- A先执行，GPU分离对照全部单卡串行、另一卡空闲；B/SP2和C与A正式计时错峰。理论、profiler覆盖、replay与整请求速度分开。没有人工GSB、没有训练权重。\n\n#### HH全集与清晰度／运动量\n\n既有n=16prompt×3seed，单卡RTX5090生成且原前后边界检查通过；CPU新增指标。配对bootstrap10k，以prompt/seed为单位，同prompt多seed相关限制保留。\n\n| HH对HHHH指标 | 平均差 / σ | 95%CI / σ | ±0.5σ双侧等价 |\n|---|---:|---|---|\n"
for row in paired:
    if (
        row["candidate"] == "HH"
        and row["reference"] == "HHHH"
        and row["category"] == "all"
        and row["mode"] == "two_sided"
        and row["metric"] in ["subject_consistency", "background_consistency", "musiq", "aesthetic", "laplacian_log_mean", "fft_high_energy_ratio", "raft_mean_flow_pixels"]
    ):
        text += f"| {row['metric']} | {row['mean_delta_sigma']:.3f} | [{row['ci95_sigma'][0]:.3f},{row['ci95_sigma'][1]:.3f}] | {row['two_sided_equivalent']} |\n"
text += "\n- HH的MUSIQ均值−1.50σ，不满足门2“四项全部≥−1σ”；Laplacian显著低且背景一致性均值较高，触发预先“可能来自模糊”警示。FFT/flow不支持同样显著下降，这只是代理警示，不是因果证明。HH仍需优先GSB，不宣布它等质胜出。\n"
text += "\n#### 低信号分离与扫描\n\nn=7prompt×seed0，单卡RTX5090，所有正式控制84条边界检查通过；只前后观察，不声称连续独占。初始化、audio和向上重噪合同见preregister。\n\n"
text += "- CTRL_SUFFIX跳低步、纯噪声高图直接用BUMP实际后缀；它对BUMP主体/背景非劣未成立。sigma扫描主体/背景/LPIPS改善，但MUSIQ从0.97到0.99回落超过预设容差，不能说“低网格无正价值”。SIGNAL_ZERO和CTRL_ZERO保留帮助解释初始化混杂，不能唯一归因。\n- 未触发预先子集门，不扩大全集确认，不事后修改规则。两个低频控制也保留，不把缺失人工验收等同通过。\n\n![sigma扫描](bump_sweep.png)\n"
text += """
| 原声代表 | 后缀控制 | σ0.99 | 低频sigma2 |
|---|---|---|---|
| P1 seed0 | ![CTRL_SUFFIX](ctrl/CTRL_SUFFIX/T01_P1/seed_0/video.mp4) | ![SIGMA990](ctrl/SIGMA990/T01_P1/seed_0/video.mp4) | ![MOTION_ONLY2](ctrl/MOTION_ONLY2/T01_P1/seed_0/video.mp4) |
"""
text += "\n#### B：通信合并的负面结果\n\nn=1prompt×seed0，2×5090，每配置完整预热+3次正式请求，wall取rank最大值中位，边界检查见原始记录。保留原每头FP8粒度和attention，仅聚合wire。\n\n| SP2配置 | 请求中位 / s | 最终latent对原路径 |\n|---|---:|---|\n"
for row in sp["trials"]:
    text += f"| {row['variant']} | {row['median_wall_s']:.3f} | " + ("逐元素相等、最大差0" if row.get("numerical_vs_legacy") else "原路径参考") + " |\n"
text += "\n- 更少调用不等于更快，本次聚合更慢，不合入默认。包装显式compiler.disable，不能说所有eager消失。5651→251是从实际调用结构推导的每步通信次数，未当作新profiler实测；字节量未少，额外本地stack/copy与重叠损失需保留解释限制。五prompt SP2与单卡HH余弦不为1，不能把单卡质量结论直接套到SP2。\n"
text += "\n#### C：VAE核心FP8候选\n\n真实7prompt×seed0的HH latent回放已完成，decoder core FP8保留FP16输入/输出边界与FP32敏感层。全decoder FP8在proj_in CUTLASS形状失败，原错误保留；channels_last无稳定收益。\n\nP1 seed0整请求，n=1prompt×seed，每配置预热+3次，单卡/SP2分别比较，边界完整；以下为正式请求中位，不是由replay外推。\n\n| 硬件 | 路径 | 请求中位 / s | DiT latent |\n|---|---|---:|---|\n"
for row in vae["requests"]:
    text += f"| {row['hardware']} | {row['variant']} | {row['median_wall_s']:.3f} | " + ("与baseline逐元素相等、最大差0" if row.get("dit_latent_regression") else "参考") + " |\n"
text += "\n- decoder RGB不是完全相等，七段PSNR约52.6–55.9dB、LPIPS约0.00034–0.00097，不据此自动批准画音质量。`cr_vae_fp8_blocks`保持默认false；HHHH采样latent与原基线相等，解码差另列。\n- 实际tile304×320、空间overlap64；加载默认256×256与生产tile分开。原生SP2 tile-parallel已经存在且保留causal overlap，不当本次新功能。\n- NVENC实际缺libnvidia-encode.so.1不能初始化；本表是此前未含流式decode/编码重叠的批次；新增任务内流式候选见后续独立报告，不混入本表收益。\n"
text += "\n#### 决策与审查\n\n- 门2三个自动关闭条件没有全部成立，不关闭路线，不宣布HH等质快速档，也不进入D1/D2训练；详细decision_v2.md。先审priority_01的HH对HHHH48对，priority_02的BUMP对HH备用48对。\n- HTML匿名双播放器、G/S/B单选、CSV导出/恢复、独立密钥；自动语法与行为检查通过，真实浏览器视觉未验收，人类评分0。\n- stage4/paired_results_v2.csv、sharpness_motion.csv、controls.md、sp2/results.md、vae_breakdown.md、STATUS完整记录；失败/重试见stage4/abnormal_runs.md。\n"
(S / "feishu_results.md").write_text(text)
print("Feishu stage4 draft ready")
