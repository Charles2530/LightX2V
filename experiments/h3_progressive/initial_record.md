### H3 四步渐进分辨率

- 目标是减少前一至两步的视频 token，保留后续全分辨率细化；先验证免训练方案，再决定切换步修复 LoRA 的训练目标。
- 本机条件为两张 RTX 5090，每张约 32 GiB。首轮先做单卡公平对照，再验证双卡 SP；不将 B300 上的耗时作为本机结果。
- 基于已有 Turbo-SLA 合并 FP8 权重、90% Sage2、视觉 patch Linear 和 LightVAE。四步、video shift 6、audio shift 3，目标 1344×768；P1/P2 为 243 帧，P5 为单首帧 I2AV 192 帧。
  - 比较 HHHH、LHHH 0.75、LLHH 0.75、LLHH 0.5 和同权重三步采样。原时间表缓存一步仅作质量风险对照，不与变分辨率同时启用。
  - 每配置单独完整预热，再连续测量三次请求。请求耗时包含编码、DiT、VAE 和保存，不含模型加载及预热。
- 本地已确认 Wan 的 `changing_resolution`、`resolution_rate`、`changing_resolution_steps` 接口，H3 原路径尚未接入。
  - H3 为 data-ward velocity，切换前计算 `x0 = x_sigma + sigma * velocity`，仅对 clean 视频 latent 逐帧做空间插值，在下一视频 sigma 用独立白噪声重加噪。
  - 音频不插值、不重置，沿原时间表更新；低、高分辨率的初始视频及切换噪声使用独立随机流，保留基线音频的初始随机流。
  - 空间 RoPE 原本已按面积归一化。低网格沿用同一空间范围，仅校正 patch 整除导致的纵横比偏差，避免重复缩放。
- 当前状态为实现与验证中，尚无可报告的正式性能或质量结果。阶段耗时和各模态实际 token 数将由本机真实请求记录；不把理论等效步数写成实测加速。
- 代码入口为 `lightx2v/models/schedulers/minimax_h3/changing_resolution.py` 和 `tools/h3_5090/run_progressive.py`；本地工作包为 `experiments/h3_progressive/`。
