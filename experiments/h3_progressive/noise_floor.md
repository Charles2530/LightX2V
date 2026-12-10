# HHHH 噪声底与计时规范

硬件为单张 RTX 5090，FP8 Turbo-SLA 合并 DiT、90% Sage2、视觉 patch Linear、LightVAE、Euler 四步，video/audio shift 6/3。正式请求均串行，另一张卡空闲。

正式样本 n=48（目标 16 prompt × 3 seed），已测质量样本 48。每个 prompt 正式采样前先做完整同形状请求预热。事件测量位于模型推理调用内，涵盖 CPU 发射空隙与 load/compute stream 完成等待，不能当 kernel 占用时间。

原 HHHH 与开启事件观测的同 seed 最终 latent 比较为 `{'video': {'equal': True, 'max_abs_diff': 0.0}, 'audio': {'equal': True, 'max_abs_diff': 0.0}}`。重复确定性与跨 seed 方差是两项不同证据。

资源协议为请求前后各一次有超时的驱动查询。边界检查通过 48/48，查询超时 0 次，观察到竞争 0 次。没有持续观测，不能称全时段独占验证。

| 指标 | 完整 3-seed prompt 数 | pooled seed 标准差 | 等价半宽 ±0.5σ |
|---|---:|---:|---:|
| subject_consistency | 16 | 0.009823 | 0.004912 |
| background_consistency | 16 | 0.014853 | 0.007426 |
| musiq | 16 | 3.125775 | 1.562887 |
| aesthetic | 16 | 0.018661 | 0.009330 |
| raft_warp_rgb_mae | 16 | 0.002733 | 0.001367 |
| highpass_temporal_mad | 16 | 0.000673 | 0.000336 |
| integrated_lufs | 16 | 4.680259 | 2.340130 |
| true_peak_4x_dbtp | 16 | 3.638150 | 1.819075 |
| first_psnr_db | 10 | 0.189263 | 0.094632 |
| last_psnr_db | 5 | 0.340360 | 0.170180 |
| first_lpips_256x448 | 10 | 0.001059 | 0.000529 |
| last_lpips_256x448 | 5 | 0.001511 | 0.000755 |
| clap_similarity | 0 | 缺失 | 缺失 |
| desync | 0 | 缺失 | 缺失 |
| face_identity_cosine | 0 | 缺失 | 缺失 |

先对每个 prompt 的三个 seed 算样本标准差，再以其方差均值开根号汇总；不是把所有 prompt 混成一个整体标准差。成对比较以 (prompt,seed) 为单位，10,000 次 bootstrap，95% CI 整体落入该指标 ±0.5σ 内才满足统计等价范围。原始 prompt 内标准差也保留在 JSON 中。

一致性及 RAFT 使用整段 4 fps，MUSIQ/美学用 16 个区间中心帧。LPIPS 使用本地 SqueezeNet v0.1 权重，端点缩放到 256×448；同 seed HHHH 对自身偏离度为 0，此值是定义上的 self-reference，不是额外重复质量测试。RAFT-small 使用 224×392、12 次迭代，遮挡/越界按双向流一致性排除，同时保留有效覆盖率；高通闪烁另存，不冒充 flow warping。

LUFS 用 pyloudnorm；true peak 是 4×过采样估计。CLAP、Synchformer、人脸身份模型无本地权重，保留缺失。人工盲测仅先提供真实 HHHH 重复对照，阶段 3 候选未生成，不伪造其余比较。

当前仅建立基线，不对渐进分辨率作等质或不等质结论。

## 阶段4清晰度与运动量噪声底

n=16prompt×3seed，HHHH真实视频，CPU计算；原始推理单卡RTX5090且48次前后边界检查通过。统计仍为prompt内seed样本方差的均值开根号。

| 指标 | prompt数 | seed标准差 | 等价半宽±0.5σ |
|---|---:|---:|---:|
| laplacian_log_mean | 16 | 0.00021317 | 0.00010659 |
| fft_high_energy_ratio | 16 | 0.00254422 | 0.00127211 |
| raft_mean_flow_pixels | 16 | 0.86238302 | 0.43119151 |
