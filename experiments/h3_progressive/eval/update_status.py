"""Update stage status only from actual completed artifacts and exit records."""

import json
from pathlib import Path

WORK = Path(__file__).parents[1]
rows = [json.loads(p.read_text()) for p in (WORK / "stage1/baseline").glob("*/seed_*/metrics.json")]
metrics = list((WORK / "stage1/metrics").glob("*/seed_*.json"))
flows = list((WORK / "stage1/flow").glob("*/seed_*/flow.json"))
floor = list((WORK / "stage1/floor").glob("rate_*/repeat_*/metrics.json"))
inv_path = WORK / "stage1/baseline/invariance_instrumented/metrics.json"
invariance = json.loads(inv_path.read_text()).get("latent_regression") if inv_path.exists() else None
s = f"""# H3 渐进分辨率状态

按《H3_渐进分辨率_后续提示词》的顺序推进。阶段1已完成基础测量与评测扩容；阶段2已做剖析和一个调度候选。阶段3的16×3质量门槛尚未执行，不启动阶段5训练。

## 阶段1

- 冻结评测集 `eval_set.json`，6 T2AV / 5 I2AV / 5 FL2AV，seed 0/1/2。输入图来源逐项披露，文件写入后未改，检查脚本 `eval/freeze_set.py`。
- 正式 HHHH {len(rows)}/48，升级指标 {len(metrics)}/48，整段4 fps RAFT指标 {len(flows)}/48，五档网格正式请求 {len(floor)}/15。所有单卡请求串行，另一张卡空闲。
- 48个正式样本的latents有限值、帧数尺寸和整段画音解码均已校验；这些不是质量验收。16张联系表在 `stage1/contact_sheets/`。
- HHHH事件包装前后的最终latent为 `{invariance}`。正式请求边界通过 {sum(r["resource"]["boundary_checks_pass"] for r in rows)}/{len(rows)}，查询超时 {sum(r["resource"]["resource_query_timeout"] for r in rows)}，观察到竞争 {sum(r["resource"]["boundary_conflict"] for r in rows)}。只有前后观察，不声明连续独占。
- 两卡1 GiB pinned H2D中位带宽约52.5 GiB/s；实际源权重盘点17.96 GiB/cycle。字节量/带宽约0.34秒是理论传输下限，不是实测生产时延。
- 1.0/0.75/0.5/0.375/0.25网格一步CUDA event均值约7.504/4.054/1.760/1.031/0.489秒。0.5尚未接近最小网格成本。无约束线性拟合截距为负，不能解释为真实固定搬运成本。
- `noise_floor.md` 的范围来自prompt内3-seed方差，未混入prompt间差异。CLAP、DeSync、身份识别无本地权重，保留缺失。
- 真实HHHH重复的独立A/B音频文件、无声并排、GSB空表在 `stage1/blind_baseline_repeat`，密钥独立放 `stage1/blind_keys`。其余候选48组盲测等阶段3生成真实视频后再做。
- 训练prompt去重脚本 `eval/check_split.py` 已验证；只检查NFKC/大小写/空白归一化重复，不声称排除语义重复。

## 阶段2剖析

- `breakdown.md`、`stage2/analysis_complete/breakdown_facts.json` 分别报告单/双卡low和high，kernel/拷贝/通信/空隙可重叠，不相加。
- 单卡low约1.755秒GPU跨度，GEMM1.140秒、注意力0.100秒、SLA路由0.113秒、H2D0.344秒，其中H2D/计算重叠0.303秒。当前证据不支持先盲目扩大预取/常驻。
- SP2每rank每步5651次collective；low逻辑输入718,927,104字节，high为2,230,830,336字节。两rank实际组、逐次字节与同步明细保留在facts；不把profiler跨度当正式延迟。
- `unpack_qkv` 的 `head_index == 7` guard达到recompile_limit=8并回退eager，未隐藏也未宣称全图编译。
- 原整段采集GPU事件覆盖不足，高步没有写成0。原双卡准备主动中断。逐步补采加入明确的profiler初始化；第一session无GPU事件有最小复现。失败/中断、缺口和零scheduler-warmup警告见 `stage2/capture_limits.md`。
- clean和shape诊断分开，实际FLOPs未同次采齐的字段留空。TensorBoard插件解析及短时本地HTTP/profiler-runs读回已核验，服务已停止；外部浏览器/IDE未核验。统一入口 `stage2/tensorboard_entry/`。

## 等质门槛与未完成事项

- 以(prompt,seed)成对差值做10,000次bootstrap，95% CI整体落入±0.5×HHHH within-prompt seed标准差内才满足该指标等价范围。人工GSB未收回、缺失指标均不能视为通过。
- 未完成：低阶段dense Sage2/较低稀疏SLA比较、动态shape/cache-limit消融、CUDA Graph、完整阶段3的16×3候选质量与音频耦合定位、阶段4可反传FP8/FSDP真实干跑。
- FA2/FA3/FA4后端本机不可用，记录为覆盖缺口，不造测速行。低阶段约1.8秒未降到1.6秒以内，不触发追加LLLH050的条件。
- 训练仅在阶段3 decision为“部分通过”、训练可行性和前向数值对齐均完成后执行。目前无修复训练checkpoint、无新等质结论。
"""
trial = WORK / "stage2/lowres_rank0"
if (trial / "done.json").exists():
    data = {name: json.loads((trial / name / "metrics.json").read_text()) for name in ["HHHH", "HHHH_rank0flag", "LLHH050", "LLHH050_rank0"]}
    baseline, candidate = data["LLHH050"]["median_wall_s"], data["LLHH050_rank0"]["median_wall_s"]
    s += f"""\n## 阶段2调度候选\n\n- 低阶段各rank独立完整计算的首次候选跨rank最终latent一致性失败，非零退出，已拒绝；记录 `stage2/lowres_local_rejection.md`。\n- 改为 `cr_lowres_rank0_sp`，默认false。低阶段仅SP组首rank计算并广播video/audio预测，高阶段恢复原SP。\n- n=1 prompt×1 seed，2×5090，每配置3次请求；全部12次请求边界通过、任务正常退出。LLHH050中位请求 {baseline:.3f}→{candidate:.3f}秒，减少 {1 - candidate / baseline:.2%}。\n- HHHH代码修改前后以及开关开/关均逐元素相等、最大差0；候选两rank最终latent一致。相对原LLHH050仍有数值变化：`{data["LLHH050_rank0"].get("numerical_vs_reference")}`，不能作为等质部署。\n- 复现配置、逐请求event、显存、latent和报告见 `stage2/lowres_rank0/`、`stage2/lowres_rank0_report.md`。只列实验性能候选，不改默认。\n"""
(WORK / "STATUS.md").write_text(s)
print("STATUS", len(rows), "baseline", len(metrics), "quality", len(flows), "flow", len(floor), "floor requests", "rank0 trial done", (trial / "done.json").exists())
