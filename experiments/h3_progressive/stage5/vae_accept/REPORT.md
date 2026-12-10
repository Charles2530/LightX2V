# VAE 解码验收与系统叠加

当前分类为 **可选，自动画质与指定系统对照通过，混合请求及人工审查待核**。已完成 96/96 对解码及 96/96 对完整画质指标；最差 PSNR 为 50.08 dB。
LPIPS 范围为 0.000265–0.000982。HHHH 与 HH 两组的四项画质和 Laplacian 共 10 个成对 CI 均落入 ±0.25σ，核心 FP8 通过预定自动画质门。

## 核心 FP8 的画质影响

| 采样路径 | 指标 | 配对数 | 均差 / σ | 95% CI / σ | ±0.25σ 等价 |
|---|---|---:|---:|---|---|
| HHHH | subject_consistency | 48 | -0.0039 | [-0.0264,0.0176] | True |
| HHHH | background_consistency | 48 | 0.1214 | [0.0441,0.2012] | True |
| HHHH | musiq | 48 | -0.0273 | [-0.0431,-0.0109] | True |
| HHHH | aesthetic | 48 | -0.0274 | [-0.0939,0.0388] | True |
| HHHH | laplacian_log_mean | 48 | -0.0043 | [-0.0081,-0.0007] | True |
| HH | subject_consistency | 48 | 0.0130 | [-0.0119,0.0357] | True |
| HH | background_consistency | 48 | 0.0485 | [-0.0338,0.1308] | True |
| HH | musiq | 48 | -0.0513 | [-0.0690,-0.0334] | True |
| HH | aesthetic | 48 | -0.0093 | [-0.0715,0.0551] | True |
| HH | laplacian_log_mean | 48 | -0.0034 | [-0.0075,0.0002] | True |

评测口径：冻结 16 个 prompt × 3 个 seed，两条采样路径分别成对比较；PSNR 与 Laplacian 使用全部原生 RGB 帧，LPIPS 使用 16 个区间中心帧、256×448。四项画质沿用既有模型与采样，10k 成对 bootstrap。逐类别及最差样本见 CSV/JSON。

5 对盲测位于 review/index.html，覆盖文字、人脸和最差 LPIPS 样本；密钥单独保存。

## 请求速度与显存

| GPU | 步数 | FP16 / s | FP8 / s | FP8+流式 / s | 组合加速 | 峰值 / GiB |
|---|---|---:|---:|---:|---:|---|
| 1 | HHHH | 37.031 | 34.538 | 33.915 | 1.092× | 15.97 |
| 1 | HH | 22.091 | 19.295 | 18.744 | 1.179× | 15.81 |
| 2 | HHHH | 21.758 | 20.299 | 20.692 | 1.051× | 12.77, 12.77 |
| 2 | HH | 13.147 | 11.684 | 12.098 | 1.087× | 12.60, 12.60 |

速度口径：P1 seed0 每配置预热后 3 次完整请求取中位，I01/F01 两种步数各 1 次，全部有效逐条速度与各 rank 峰值见 speed_summary.csv。完整 wall 含 DiT、AV 解码、编码保存，多 rank 取完成时间最大值；资源失败的批次只保留原始数据，不进入上表。

各 rank 的完成耗时与原始峰值保存在请求 JSON；流式对同精度串行的全帧数值及编码 AV 载荷见 stacked_validation.json。
requests_sp1 已核 10 组编码 AV 载荷，全部相等=True。
requests_sp2_case_local 已核 10 组编码 AV 载荷，全部相等=True。

## 两步单卡的非 DiT 开销

| 分项 | 中位 / s |
|---|---:|
| 文本/条件编码 | 0.4544 |
| 音频 VAE | 0.0277 |
| 视频流水（含解码/拷贝/编码） | 2.8251 |
| 编码/mux线程活跃wall | 0.8251 |
| uint8/D2H（含等待GPU） | 0.5718 |
| 解码CPU提交wall | 2.0151 |

文本与音频 VAE 沿用同步 profiler region；视频流水与编码线程有重叠。D2H 计时包含等待前序 GPU，producer 只反映 CPU 提交，不能相加当作纯 kernel 时间。文件 mux/写盘包含在编码线程，Python 调度尚未与 GPU 等待完全分离；本阶段据实记录，不扩展优化。

## 局限与待验证

人工 GSB、CLAP、DeSync 和身份指标尚缺。FP8 量化差异与流式调度等值分别判断，默认配置保留。

SP2 最终批按同一输入和步数相邻运行 FP16→FP8→FP8+流式，各自独立预热，再更换输入。原先先跑完所有 FP16 再切 FP8 的顺序在采样 latent 回归中失败；相邻配对对照不代表混合请求状态问题已解决。保留原全局 tile 归属会减少时间并行度，流式相对 FP8 单独开启的收益按实测判断。

SP2 首轮及 retry2 均在 FP8 四步 P1 保存后停止推进，速度全部不采纳。retry2 的 SIGUSR1 栈显示 rank0 已在异常收尾的 destroy_process_group，rank1 在下一次请求的 barrier；原始异常被非对称收尾遮住。新诊断先记录异常及回归冲突，并让两 rank 一致退出。进程退出后的 GPU1 无 PID/100% 状态已通过新 CUDA context 同步探针恢复，双 rank collective 探针通过；这不代表完整 SP2 叠加通过。原始日志、硬件状态及失败记录保留在 sp2_hardware_block.json、abnormal_runs.md。

P1 子集诊断的 FP16/FP8 两步及四步 latent 全部精确等值；其旧版 SP2 FP8+stream 四步 warmup 与原生同精度 RGB 不等，最大 uint8 差 17，该批速度不采纳。

冻结 P1 的修后 SP2 VAE 回放已保留原生全局 tile 执行 rank，15 个 chunk、243 帧全 float/uint8 精确等值=True。旧逐 clip 重分配改变执行 rank；同输入和已核权重的跨 rank decoder 输出不同，保留归属恢复等值。完整请求正式批次另行验收，详见 SP2_DIAGNOSIS.md。

## 复现与产物

replay.py 生成固定 latent 解码对；evaluate.py 支持 CPU 分片；stacked_requests.py 运行完整请求，streaming.py 提供任务内单/双卡因果流式接线。完整逐条结果在 replay/、quality_paired.csv、worst_cases.json，预先门槛见 preregister.md。
