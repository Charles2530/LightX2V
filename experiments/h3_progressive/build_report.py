"""Summarize this local study from its actual artifacts and exit records."""

import json
import shlex
import statistics
from pathlib import Path

ROOT = Path(__file__).parent.resolve()
identities = {
    "P1": ("task_p1_retry2.json", "resource_check_p1.json"),
    "P1_confirm": ("task_p1_confirm_retry.json", "resource_check_p1_confirm.json"),
    "P2": ("task_p2.json", "resource_check_p2.json"),
    "P5": ("task_p5.json", "resource_check_p5.json"),
    "P1_sp2": ("task_sp2_retry.json", "resource_check_sp2.json"),
    "P2_ablation": ("task_ablation.json", "resource_check_ablation_partial.json"),
    "FL2AV": ("task_fl2av.json", "resource_check_fl2av.json"),
    "P2_ablation_confirm": ("task_ablation_confirm.json", "resource_check_ablation.json"),
}
rows = []
commands = []
for group, (task_name, resource_name) in identities.items():
    task = json.loads((ROOT / task_name).read_text())
    resource = json.loads((ROOT / resource_name).read_text())
    accepted = task.get("returncode") == 0 and resource.get("resources_clear") is True
    gpu = "0,1" if group == "P1_sp2" else ("0" if group in ["P1", "P1_confirm", "FL2AV"] else "1")
    commands.append(f"## {group}\n\n```bash\nCUDA_VISIBLE_DEVICES={gpu} " + shlex.join(task["command"]) + "\n```\n")
    for file in sorted((ROOT / group).glob("*/metrics.json")):
        d = json.loads(file.read_text())
        measurements = d["measurements"]
        row = {
            "group": group,
            "variant": d["variant"],
            "request_mean_s": d["mean_wall_s"],
            "dit_mean_s": statistics.mean(sum(m["ranks"][0]["profiles"]["Run Dit every step"]) for m in measurements),
            "requests": len(measurements),
            "accepted_for_latency": accepted,
            "exit_code": task.get("returncode"),
            "resource_check": resource_name,
            "metrics": str(file),
            "video": str(file.parent / "measured_0.mp4"),
            "seed": d["seed"],
            "task": d["task"],
        }
        rows.append(row)
(ROOT / "experiment_inventory.json").write_text(json.dumps(rows, indent=2) + "\n")
(ROOT / "COMMANDS.md").write_text("# 实际执行命令\n\n相对路径按项目根目录解析；MASTER_PORT 可为独立单卡进程分别指定，双卡用 torch.distributed.run。\n\n" + "\n".join(commands))
accepted = [r for r in rows if r["accepted_for_latency"]]
s = """# H3 渐进分辨率首轮实验

推理功能已实现并推送 `Charles2530/LightX2V` 的 `main`。功能提交 `b507ef81`，条件前缀说明 `921a22bb`。提交仅涉及 5 个功能、配置、说明文件；本地测试未上传。

当前结论是空间 token 缩减有可测速度收益，但 LLHH 尚未通过跨场景质量门槛。修复 LoRA 仅完成训练前置核查，没有训练权重。

## 通过退出与资源检查的时延

FP8 合并 Turbo-SLA 权重、90% Sage2、LightVAE、Euler、video/audio shift 6/3，ultrafast 编码。每配置一次完整预热后连续三次请求。包含编码、采样、VAE、保存；不含加载、预热。DiT 合计为四步或三步的 `Run Dit every step` 之和，包含调度器开销，不累加其嵌套子计时。

| 场景 | 配置 | 请求均值 / 秒 | DiT 合计 / 秒 | 对本组四步请求加速 |
|---|---|---:|---:|---:|
"""
for row in accepted:
    base = next(r for r in accepted if r["group"] == row["group"] and r["variant"] == "HHHH")["request_mean_s"]
    s += f"| {row['group']} | {row['variant']} | {row['request_mean_s']:.3f} | {row['dit_mean_s']:.3f} | {base / row['request_mean_s']:.2f}× |\n"
s += """
- P2 为面包店 T2AV 243 帧；P5 为拉面 I2AV 192 帧；FL2AV 为固定人物首尾帧 124 帧。均为 1344×768。各组只与自身四步比较。
- P1 单卡及双卡完整视频已生成，但资源检查记录了查询超时，时延保留为初测；首个噪声消融进程在缓存配置分支异常退出，也不进入上表。原始记录没有删改。
- 通过资源检查表示指定 GPU 区间未观察到外来任务，不保证 CPU／共享存储隔离。P2、FL2AV 和补充消融的采样间隔容限显式设为 4 秒，原始采样保留。

## 质量证据

- VBench 子集使用现有代码和本地 DINO、CLIP、MUSIQ、美学权重，固定 16 个等分区间中心帧。每组 1 个 seed；不是完整 VBench 总分或人类盲测。
- P1 pooled LLHH 0.5 的 MUSIQ 61.121→54.189；P5 虽然 MUSIQ 接近基线，背景一致性和美学仍下降。
- FL2AV LHHH 0.75 的 MUSIQ 69.059→69.417，首帧/尾帧 PSNR 34.266/31.778→34.290/31.559 dB；LLHH 0.5 的 MUSIQ 降至 51.093。单个样本不能证明无损。
- P2 fresh LLHH 0.5 的 MUSIQ 73.759 高于四步 68.950，但背景一致性 0.7764→0.7287。缓存一步为 31.890 秒，MUSIQ 60.362、美学 0.5744；不能只选一致性分数报收益。
- MP4 可解码和音频 RMS 不等同于音质、语音内容或音画同步验收。没有产出 DeSync、LPIPS 或盲测分数。

原始质量数据见 `vbench_subset.json`、`vbench_fl2av.json`、`vbench_ablation.json`；媒体与首尾帧见 `media_diagnostics.json`、`fl2av_endpoint_metrics.json`。P1 接触表已生成，但本机图像查看工具不支持显示，未声称完成人工画质验收。

## 实现与范围

- `lightx2v/models/schedulers/minimax_h3/changing_resolution.py` 继承原调度器。切换前用 `x0 = x_sigma + sigma*v`，逐帧空间插值，再在下一视频 sigma 重加噪；帧数与音频更新保持原时间表。
- Qwen 参考前缀保持原样，VAE 条件 rows 低阶段 area 下采样、高阶段精确恢复。FL2AV 实测前缀 2,192 行中纯文本标签 172、视觉标签 2,020，另有 VAE 条件 2,016、目标视频 37,296、音频 414，总计 41,918。
- 低高布局和空间 RoPE 同步切换，音频 RoPE 默认使用全画布位置。支持一次切换；拒绝 Ref2AV、source regeneration、draft、LCM、feature cache 组合。
- 已实测单卡 T2AV/I2AV/FL2AV 的 FP8+Sage2 路径以及双卡 T2AV 执行。INT8、八卡、off-grid sigma、条件重编码未完成实际验证。SP 的部分逐头后处理达到 Dynamo 重编译上限并回退 eager，不声称完整 CUDA Graph。
- 32 项本地 CPU 回归通过；全仓 pre-commit 通过。测试日志 `pytest_final.log`、`precommit_docs.log`，推送记录 `push.log`、`push_docs.log`。

## 训练状态

官方 H3 架构与 312 个 Turbo-SLA LoRA 投影的 shape 合同已核对，rank/alpha=128。底座 BF16 约 61.70 GiB，LoRA 权重、梯度与 FP32 Adam 状态的简化下限约 7.73 GiB，已超过两卡 63.69 GiB，尚未计激活。需要先实现并验证 CPU offload 或可训练量化路径，并完成同一真实输入的数值对齐。

可训练 Diffusers/PEFT 依赖独立位于 `runtime/h3_train/`；`training_preflight.json` 明确记录训练步数 0、数值对齐未完成。训练集构建、修复训练、60–100 组 FL2V 泛化及同步验收仍未完成。

实际命令见 `COMMANDS.md`。完整文件清单、退出状态与资源采样见 `experiment_inventory.json` 和各 task/resource JSON。所有产物在当前项目的 `experiments/h3_progressive/`。
"""
verification = json.loads((ROOT / "feishu_validation.json").read_text())
s += f"\n## 飞书读回核验\n\n读回版本 {verification['revision']}，{verification['tables']} 个表格、{verification['media_blocks']} 个视频文件块。24 个视频均在表格单元格内且有文件 token。已中断的跨 Prompt 上传使用原工具断点续传完成，没有另建重复表格。证据为 `feishu_validation.json`、`feishu_final_readback.json`。\n"
(ROOT / "REPORT.md").write_text(s)
print("candidates", len(rows), "requests", sum(r["requests"] for r in rows), "accepted_candidates", len(accepted), "accepted_requests", sum(r["requests"] for r in accepted))
