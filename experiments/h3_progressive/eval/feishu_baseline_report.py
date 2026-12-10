"""Readable baseline timing/noise tables with explicit sample/resource scope."""

import json
import statistics
from pathlib import Path

WORK = Path(__file__).parents[1]
manifest = json.loads((WORK / "eval_set.json").read_text())
noise = json.loads((WORK / "stage1/noise_floor.json").read_text())
rows = [json.loads(p.read_text()) for p in (WORK / "stage1/baseline").glob("*/seed_*/metrics.json")]
s = """#### 48 个 HHHH 基线与噪声底

- n=16 prompt × 3 seed，共 48 个正式样本；单卡 RTX 5090，另一卡空闲；同形状完整预热后测量，四步 Euler、FP8 Turbo-SLA、90% Sage2、LightVAE、ultrafast。
- 48 个样本均有最终 video/audio latent、逐步音频状态和完整原声 MP4；全部通过整段解码、帧数/尺寸与有限数值校验。只是文件与数值校验，不是质量通过。
- 48 次正式请求的前后边界查询均完整、未观察到外来 PID；没有连续资源观测，不能排除区间内瞬态干扰。请求内 CUDA event 记录实际完成跨度，包括发射空隙/等待，不是 kernel 时间总和。

下表每行 n=1 prompt × 3 seed，硬件与资源口径同上；请求为三 seed 均值，非三次同 seed 复测。

| 场景 | 任务／帧数 | 请求均值 / 秒 | 四步 CUDA event 合计均值 / 秒 |
|---|---|---:|---:|
"""
for item in manifest["prompts"]:
    data = [r for r in rows if r["id"] == item["id"]]
    s += f"| {item['id']} | {item['task']}／{item['num_frames']} | {statistics.mean(r['wall_s'] for r in data):.3f} | {statistics.mean(sum(x['dit_cuda_event_ms'] for x in r['steps']) / 1000 for r in data):.3f} |\n"
s += """
噪声底表使用 n=16 prompt × 3 seed，CPU 评测；首帧指标只覆盖 10 个有图条件的 prompt，尾帧只覆盖 5 个 FL2AV。先求 prompt 内三 seed 方差，再汇总其均值开根号。

| 指标 | 完整三 seed 的 prompt 数 | seed 标准差 | 等价范围半宽 ±0.5σ |
|---|---:|---:|---:|
"""
for r in noise["metrics"]:
    a = r["pooled_within_prompt_seed_std"]
    b = r["equivalence_half_width"]
    s += f"| {r['metric']} | {r['n_complete_prompts']} | " + (f"{a:.6f} | {b:.6f}" if a is not None else "缺失 | 缺失") + " |\n"
s += """
- 一致性和 RAFT warping 为整段 4 fps；MUSIQ/美学为 16 帧。LPIPS 使用 SqueezeNet、端点缩放至 256×448；它与 PSNR 都不替代身份或口型验收。
- 成对差值的 10,000 次 bootstrap 95% CI 必须整体在对应 ±0.5σ 范围内，才满足该指标等价条件。当前仅生成 HHHH，未计算新方案与它的等价结论。
- CLAP、Synchformer、人脸识别模型缺失，仍标缺失。人工 A/B 独立音频文件、无声并排及 GSB 模板先提供真实 HHHH 重复对照；完整 16×3 方法盲测在阶段 3 有真实候选后生成。
- 原路径 HHHH 与新增 event 包装在 P1 seed0 最终 latent 最大绝对差均为 0。原始重复与 frozen 16×3 的跨 seed 噪声底是不同证据。
- 16 张联系表已按每 prompt 的 3 seed × 8 时间点生成。文件入口 `stage1/contact_sheets/`，评测集 `eval_set.json`，指标 `stage1/metrics/`、`stage1/flow/`，噪声底 `noise_floor.md`。
- 功能观测工具已推送 GitHub `98ed1798`，只含功能和说明，不含测试。所有阶段实际进展见 `STATUS.md`。
"""
(WORK / "stage1/feishu_baseline_report.md").write_text(s)
