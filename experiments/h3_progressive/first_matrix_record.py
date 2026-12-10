import json
import statistics
from pathlib import Path

root = Path(__file__).parent
rows = []
for name in ("HHHH", "LHHH075", "LLHH075", "LLHH050", "HHH"):
    d = json.loads((root / "P1" / name / "metrics.json").read_text())
    rows.append((name, d["mean_wall_s"], statistics.mean(sum(m["ranks"][0]["profiles"]["Run Dit every step"]) for m in d["measurements"])))
text = """#### 渐进分辨率首轮对照

- 五组均使用 P1、相同合并权重、seed、时长、Euler 和编码设置；各自完整预热后连续测三次。
- 这一轮的资源检查发现一次 GPU 状态查询超时，严格 `resources_clear` 未通过。下列为原始初测计时，保留排查，不作为最终无干扰性能证据；补测尚在安排。

| 配置与完整原声视频 | 请求均值 / 秒 | DiT 合计 / 秒 | 对四步请求加速 |
|---|---:|---:|---:|
"""
for name, wall, dit in rows:
    text += f"| {name} ![{name}](P1/{name}/measured_0.mp4) | {wall:.3f} | {dit:.3f} | {rows[0][1] / wall:.2f}× |\n"
text += """
- 0.75 倍低分辨率前向约 4.1 秒，约为全分辨率约 7.5 秒的 55%；0.5 倍低网格为 24×42 latent、18,144 个视频 token。阶段时间来自真实请求，不用等效步数代替。
- 这些改变会改变视频与音频预测，不能据速度称为有效无损方案。媒体整段可解码只证明文件可读，不证明人脸、文字、运动、音质或同步通过。
- 本机工具无法显示视频接触表，当前不宣称已完成人工画质审查；完整原声视频保留在表格内，需逐段听看和后续客观指标。
- 按实施手册调整后，采用最近 patch 倍数（0.75 对应 36×64）、pooled 低噪声、fresh 切换噪声、bicubic clean-latent 上采样、area 条件下采样；音频 RoPE 固定全分辨率值。
  - pooled 在非整数倍率下可能引入相邻噪声相关性；归一化到单位方差不等于独立白噪声。fresh 初始噪声需作为独立消融。
  - 32 项本地 CPU 回归已通过；功能文件检查与全仓 pre-commit 已通过。
- 功能已推送至 GitHub 现有 main：`b507ef81`，提交只含 5 个功能、配置及说明文件，不含测试、环境或实验产物。
  - https://github.com/Charles2530/LightX2V/commit/b507ef81
- 训练部分尚未开始。仓库已存在 `lightx2v_train` 的 H3 SFT/DMD 路径，但当前 Sage2 推理后端不能直接当可反传训练前向。需先完成同输入数值对齐、数据集划分和两卡显存方案，不把新建训练配置视为训练完成。
"""
(root / "first_matrix_record.md").write_text(text)
