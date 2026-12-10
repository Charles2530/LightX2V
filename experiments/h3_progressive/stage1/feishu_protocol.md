### 测量规范与评测扩容

- 本阶段只生成 HHHH 基线，不据旧单 seed 结果选默认渐进方案。固定评测集为 16 prompt × 3 seed，包含 6 T2AV、5 I2AV、5 FL2AV；seed 固定为 0、1、2。
  - 覆盖人脸说话、文字、细纹理、运动、音乐／环境声、多人场景。
  - 参考图来源逐项记录；部分 FL2AV 首尾图来自上一轮生成视频，不能当真实视频数据集。训练 prompt 的 NFKC、大小写、空白归一化去重脚本已建立；它不保证语义无重叠。
- 改用请求内部逐步 CUDA event，并记录网格、Qwen 前缀及其中的文本／视觉标签、VAE 条件视频、目标视频、音频实际行数。
  - 请求前后各查询一次 GPU；另一张卡空闲。边界查询超时单列 `resource_query_timeout`，不终止请求，也不等同于观察到资源竞争。
  - 仅有边界采样，不能宣称整个区间绝无瞬态外来任务。正式请求不与另一张卡的独立推理同时进行。
- 同一 P1、seed 0，对未开启观测和开启事件观测的 HHHH 做实际重复。最终 video/audio latent 逐元素一致，最大绝对差均为 0。
- 当前实际 block CPU 源张量一轮合计 17.96 GiB，全部 pinned；这是张量盘点，不是 PCIe 实测流量。后续测串行 1 GiB H2D 和五种网格的时间下限。
- 一致性升级为整段 4 fps；MUSIQ／美学保留 16 帧。LPIPS 单列同 seed 偏离度，新增首尾帧距离、LUFS、4×过采样 true peak 和 RAFT warping。
  - 未发现本地 CLAP、Synchformer 或人脸身份模型，相关指标标缺失，不用音频 RMS 或 DINO 替代。
- 新的等质规则为成对差值 10,000 次 bootstrap 的 95% CI 全部落入 ±0.5×HHHH seed 间标准差。指标缺失、人工 GSB 未收回都不能视为通过。
- 当前为基础设施与 HHHH 采样中。完成状态、未确认事项持续更新到 `experiments/h3_progressive/STATUS.md`；本阶段不训练修复 LoRA。
