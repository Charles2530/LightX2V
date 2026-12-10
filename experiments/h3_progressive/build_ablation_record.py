import json
import statistics
from pathlib import Path

root = Path(__file__).parent
q = json.loads((root / "vbench_ablation.json").read_text())["metrics"]
quality = {}
for metric, values in q.items():
    for value in values:
        quality.setdefault(Path(value["video_path"]).parent.name, {})[metric] = value["video_results"]
names = ["HHHH", "HHH", "LLHH050FRESH", "LHHH075FRESH", "DPCACHE3"]
base = json.loads((root / "P2_ablation_confirm/HHHH/metrics.json").read_text())["mean_wall_s"]
s = """#### 噪声与计算步数对照

- P2 同一进程、相同模型与输入，分别完整预热，再连续测三次；资源检查通过。首个探索进程在最后的缓存配置分支退出异常，其已生成视频留在本地，本表使用正常退出的完整复跑。
- 三步采样会重新分布时间步；DPCache 保留四步时间表、仅前三步真实计算；渐进方案保留四步时间表和四次模型前向，减少低阶段的空间 token。DPCache 已独立校准，实际计算索引为 `[0,1,2]`。

| 完整原声视频与配置 | 请求均值 / 秒 | DiT 合计 / 秒 | 对四步请求加速 |
|---|---:|---:|---:|
"""
for name in names:
    d = json.loads((root / "P2_ablation_confirm" / name / "metrics.json").read_text())
    dit = statistics.mean(sum(m["ranks"][0]["profiles"]["Run Dit every step"]) for m in d["measurements"])
    s += f"| {name} ![{name}](P2_ablation_confirm/{name}/measured_0.mp4) | {d['mean_wall_s']:.3f} | {dit:.3f} | {base / d['mean_wall_s']:.2f}× |\n"
s += """
| 配置 | 主体一致性 | 背景一致性 | MUSIQ | 美学质量 |
|---|---:|---:|---:|---:|
"""
for name in names:
    r = quality[name]
    s += f"| {name} | {r['subject_consistency']:.4f} | {r['background_consistency']:.4f} | {r['imaging_quality_raw_0_100']:.3f} | {r['aesthetic_quality']:.4f} |\n"
s += """
- fresh LLHH 0.5 比本轮四步请求快约 1.45 倍，MUSIQ 68.950→73.759、美学接近，但背景一致性 0.7764→0.7287；只说明不同质量维度存在取舍，未通过跨 prompt 等质验证。
- 原 pooled LLHH 0.5 在 P2 的 MUSIQ 为 71.198、背景一致性 0.7623；fresh 提高成像分数的同时降低背景一致性。当前不据一个 seed 改生产默认。
- 缓存一步为 31.890 秒，MUSIQ 60.362、美学 0.5744；不能因主体／背景一致性分数较高就忽略细节损失。直接三步为 29.492 秒，MUSIQ 66.337，仍需人工画音评估。
- 指标沿用同一 VBench 代码与固定 16 帧采样；没有测得 DeSync、完整 VBench 总分或人类盲测结果。
"""
(root / "ablation_record.md").write_text(s)
