"""Write final noncontradictory stage state with explicit unverified gates."""

import json
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
S = WORK / "stage3"
acceptance = json.loads((S / "acceptance.json").read_text())
assert acceptance["automatic_deliverables_complete"]
summary = json.loads((S / "full_report/paired_summary.json").read_text())
feishu = json.loads((S / "feishu_validation.json").read_text())
noise = json.loads((WORK / "stage1/noise_floor.json").read_text())
std = {r["metric"]: r["pooled_within_prompt_seed_std"] for r in noise["metrics"]}
s = f"""# H3 渐进分辨率状态

阶段3的自动实验、统计与盲测材料已完成。当前自动证据倾向不通过免训练推荐门槛；`decision.md`仍是初稿，等用户回收GSB后定稿。没有启动修复LoRA训练。

## 本轮自动交付

- 冻结16 prompt×seed0/1/2（6 T2AV、5 I2AV、5 FL2AV）未改。全集5配置×48=240条重新生成，没有复用筛选视频；每配置48份图像/音频指标与48份4fps RAFT指标、最终AV latent和逐步音频状态齐全。
- 子集筛选7配置×7=49条；音频回放A7条；有效视频单项消融4×7=28条。原无效FULLCOND7条独立保留，不计有效消融。
- 所有240条正式全集请求的前后边界观察完整，无外来PID，查询超时0；单卡RTX5090串行，另一卡空闲。不宣称连续资源独占或CPU/存储完全隔离。
- 同seed HHHH对阶段1的最终video/audio latent始终逐元素相等，最大差均为0。53项回归通过，全仓pre-commit通过。
- 样本/媒体/有限数值检查均通过，但不等于画质、音质或同步通过。实际命令和退出记录见`stage3/COMMANDS.md`、`execution_records.json`。

| 全集配置 | n | 请求均值 / s | DiT均值 / s | 同速对手 |
|---|---|---:|---:|---|
"""
for name in ["HHH", "HH", "LLHH050", "LLHH050_BUMP010", "LLLH050"]:
    r = summary[name]
    rival = "HH" if name.startswith("LLLH") else "HHH" if name.startswith("LLHH") else "步数基线"
    s += f"| {name} | 16×3 | {r['mean_wall_s']:.3f} | {r['mean_dit_s']:.3f} | {rival} |\n"
s += """
三种渐进相对HHH/HH速度优势约14%/14.5%/9.6%，但按阶段1±0.5σ和10k成对CI，可判断的自动非劣指标分别仅1/12、2/12、0/12通过。多项一致性、端点保真和音频偏离不满足条件；不把速度优势自动解释为“部分通过、可以训练”。逐类别/任务的原单位差、σ差和CI见`stage3/paired_results.csv`、`category_results.csv`、`category_speed.md`。

## 音频定位与单项消融

- 回放A在每个低步后把音频替为HHHH同索引状态，切换时逐元素一致；仍3/7样本最终LUFS偏离超过0.5σ（约2.34LU）。按预先固定规则停止B/C/D，不把未执行项记失败。高步对不同视频轨迹的响应也会影响音频；latent/RMS/LUFS不能替代语义音质与同步。
- 视频单项消融为请求sigma+0.05/+0.10、bilinear+Gaussian、全图VAE条件。BUMP010被补选全集；为保持单调，实际切换σ约0.946368、实际抬升约0.089226，不是精确未裁剪+0.10；剩余后缀同步缩放，AdaLN按真实时间对精确重建。
- FULLCOND首批T2AV误重建RoPE，已标无效并保留。修复后独立批次与旧screen仍有差异，来源不唯一；同模型进程匹配开/关控制完全相等。全集按最终实现全部重新生成，不混用迭代中screen输出。
- 筛选输入仍被包含在全集内，存在选择重用影响；按(prompt,seed)bootstrap也不能保证同prompt多seed独立。CI属于本数据集的自动证据，不外推普遍等质。

## 用户审查与决策门

- `stage3/blind_review/`有6套×48对=288对：三种渐进分别对HHHH和同速HHH/HH。每对独立原声A/B和无声并排，GSB表均为空，未填任何人工结果。
- GSB填写B相对A的画质/音频/同步G/S/B；密钥单独存`stage3/blind_keys/`，审查时不查看。解盲后再按候选侧计算Bad率，不能直接把表中B项数当候选Bad率。
- `stage3/contact_sheets_full/`有16张8时间点、各配置/seed联系表；子集7张联系表另存。人工GSB未回收，CLAP、DeSync、人脸身份无本地权重，均为未验证，不算通过。
- 当前自动证据不支持推荐免训练方案替代同速少步基线；不自动进入训练。人工回收后定稿，若免训练门槛不通过，训练是否继续交由用户决定；阶段4真实可反传FP8/FSDP前后向数值对齐仍未完成。

## 同步、源码和边界

"""
s += f"- 飞书读回版本{feishu['revision']}，累计{feishu['media']}个完整视频文件块，全部有token且位于表格单元格内；其中本轮五组全集240段。上传中断均先读回，再按原state续传，没有重建重复表。\n"
s += """- 本轮功能提交`cf6706b3`，T2AV条件no-op修正`f49c85ec`，均已推送GitHub main，不含测试文件。默认HHHH与原单lift关闭消融路径保持数值不变。
- 保留异常：FULLCOND无效首批、一次启动顺序重试、CPU指标误中断后恢复、中途数量审计、隐藏CUDA导致测试导入失败；见`stage3/abnormal_runs.md`。正常环境重跑53项测试通过。
- 本轮单卡日志没有观测到recompile_limit/eager回退消息，不据此声称编译完全覆盖；阶段2SP2原guard/eager回退记录仍保留。
- 可选阶段2b仅CPU比较既有P1 latent；rank0方案并非逐位等同单卡，不能把一个样本数值接近直接当质量结论。没有在主线单卡期间运行新的SP2任务，也未实现/宣称SP2通信合并收益。

## 前两阶段保留事实

- 阶段1：48个HHHH基线、噪声底、五档网格15次测量、两卡H2D完整。1.0/0.75/0.5/0.375/0.25网格单步约7.504/4.054/1.760/1.031/0.489秒；0.5未接近最小成本，旧1.6秒才测LLLH的限制已撤销。
- 阶段2：单/双卡低高步时间线、通信和编译缺口已记录；默认关闭的rank0低步调度在P1降低SP2 LLHH请求约6.58%，但有数值差，不作为质量等价证据。
- 理论MAC、H2D字节/带宽下限、profiler覆盖和正式请求CUDA event分别报告，不混为实测加速。旧单seed实验只作历史，不替代本轮全集结论。
"""
(WORK / "STATUS.md").write_text(s)
print("Final STATUS written; GSB pending, no training checkpoint")
