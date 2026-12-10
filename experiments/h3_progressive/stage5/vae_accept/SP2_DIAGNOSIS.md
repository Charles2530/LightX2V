# SP2 流式执行归属诊断

SP2 流式在最终同 case 邻接配对批次中通过数值与资源验收：18 行、六组完整 RGB/uint8 等值、十组编码 AV 载荷等值，资源 clear1551、cleanup0。逐 clip 重新均分 tile 会改变执行 rank 并产生同精度 RGB 差异；保留原生全局归属恢复等值。原 mode-major 混合请求的采样 latent 回归问题仍未解决，最终结果只覆盖下述相邻配对口径。

| 检查 | 原始证据 |
|---|---|
| 初次及 retry2 隐藏异常 | rank0 在 `Pipeline.__exit__→destroy_process_group`，rank1 在下一请求 barrier；原异常尚未取到，原批速度全部拒绝 |
| P1 子集同步验收 | FP16/FP8 两步及四步共12次最终 AV latent 精确相同；未复现原首FP8异常 |
| P1 子集流式校验 | SP2 FP8 四步 native vs stream 最大 uint8 差17，243帧，未继续计时 |
| 同 rank 重复相同 tile | 四个探针 tile 全部逐元素相同 |
| 同输入跨 rank | 四个 tile latent SHA256 各自一致；输出最大绝对差分别0.229736、0.164063、0.113770、0.078369 |
| FP8 权重 | decoder weight/weight_scale/bias hashes 无冲突；首轮尚未检查 post_quant_conv 和非 weight buffers |
| 冻结 P1 完整回放 | 14 clips×15 tiles=210，原生全局均分每 rank105个；旧流式逐clip按8/7分配，全部15个输出 chunk 有差异，最大 uint8 差6–14 |
| 探针资源 | clear178，退出0，两卡各1MiB/0%/P8，无外来进程 |

原生 `_decode_parallel` 对全部210个 tile 连续均分，因此前7个 clip 属于 rank0、后7个属于 rank1。逐 clip 的8/7分配改变了大量 tile 的执行设备。即使两 rank 输入及已检查权重一致，同 tile 在两 rank 的输出也不等，因此调度重排不能直接声称数值等价。当前证据能定位到执行归属变化，不足以唯一解释跨 rank 数值差的底层原因；后续探针补查 post_quant_conv、buffers 及其输出。

任务内 `streaming.py` 的修复按每 clip 与原全局 rank 区间的交集分配任务，保持 tile 的执行 rank。rank0 后半段没有本地 tile 时使用首 clip 留下的 shape/dtype/device 模板接收；原空间 stitch、因果 blend 与 tail crop 保持同一函数。代价是时间并行度可能下降，是否有叠加收益必须用完整请求重新测量。

CPU27项检查覆盖原有8项因果/tail回归、7/11/14clip与1/15/16空间tile在2/3rank上的18项所有权回归，以及rank0无本地tile的接收。全部通过。后续 GPU 冻结回放与最终邻接 18 行对照均通过；原失败输出与速度保留且不纳入验收。

修后 GPU 冻结回放 `sp2_decode_probe_fixed` 已完成：243帧的15个chunk全部float逐元素相等、uint8最大差0；资源clear179、退出0、两卡各1MiB/0%/P8。补查decoder全部注册buffers及post_quant_conv权重无跨rankhash冲突，四tile的postquant输出hash也一致，跨rank差发生在decoder内部。底层算子差异仍未唯一定位，当前修复只要求保留原tile执行归属。完整 mode-major 批 `requests_sp2_fixed` 在 FP8 首个 P1 的采样 latent 回归失败，video/audio 最大绝对差 5.961133/0.796836；P1-only 四条 FP16/FP8 对照没有该失败。最终改为 `requests_sp2_case_local`，同一输入/步数相邻 FP16→FP8→FP8stream，每路径独立 warmup，再更换输入，保留完整 18 行/30 次测量请求和全部严格回归。该对照通过不代表混合状态已修复。P1 四步 FP16/FP8/stream 为 21.758/20.299/20.692 秒，两步为 13.147/11.684/12.098 秒；stream 比仅 FP8 慢 1.9%/3.5%，分类可选。
