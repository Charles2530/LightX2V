#### 48 个 HHHH 基线与噪声底

- n=16 prompt × 3 seed，共 48 个正式样本；单卡 RTX 5090，另一卡空闲；同形状完整预热后测量，四步 Euler、FP8 Turbo-SLA、90% Sage2、LightVAE、ultrafast。
- 48 个样本均有最终 video/audio latent、逐步音频状态和完整原声 MP4；全部通过整段解码、帧数/尺寸与有限数值校验。只是文件与数值校验，不是质量通过。
- 48 次正式请求的前后边界查询均完整、未观察到外来 PID；没有连续资源观测，不能排除区间内瞬态干扰。请求内 CUDA event 记录实际完成跨度，包括发射空隙/等待，不是 kernel 时间总和。

下表每行 n=1 prompt × 3 seed，硬件与资源口径同上；请求为三 seed 均值，非三次同 seed 复测。

| 场景 | 任务／帧数 | 请求均值 / 秒 | 四步 CUDA event 合计均值 / 秒 |
|---|---|---:|---:|
| T01_P1 | t2av／243 | 37.126 | 30.168 |
| T02_P2 | t2av／243 | 37.233 | 30.296 |
| T03_FACE | t2av／243 | 37.174 | 30.085 |
| T04_TEXT | t2av／243 | 37.020 | 30.054 |
| T05_FUR | t2av／243 | 37.258 | 30.225 |
| T06_CONCERT | t2av／243 | 37.575 | 30.485 |
| I01_P5 | i2av／192 | 30.687 | 24.427 |
| I02_FACE | i2av／192 | 30.257 | 24.097 |
| I03_ANIMAL | i2av／192 | 30.091 | 23.977 |
| I04_BAKERY | i2av／192 | 30.070 | 23.942 |
| I05_SHIP | i2av／192 | 30.126 | 23.972 |
| F01_CLAP | fl2av／124 | 20.655 | 16.066 |
| F02_RAMEN | fl2av／124 | 20.905 | 16.263 |
| F03_BAKERY | fl2av／124 | 20.613 | 16.031 |
| F04_SHIP | fl2av／124 | 20.597 | 16.057 |
| F05_STATIC_FACE | fl2av／124 | 20.489 | 15.929 |

噪声底表使用 n=16 prompt × 3 seed，CPU 评测；首帧指标只覆盖 10 个有图条件的 prompt，尾帧只覆盖 5 个 FL2AV。先求 prompt 内三 seed 方差，再汇总其均值开根号。

| 指标 | 完整三 seed 的 prompt 数 | seed 标准差 | 等价范围半宽 ±0.5σ |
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

- 一致性和 RAFT warping 为整段 4 fps；MUSIQ/美学为 16 帧。LPIPS 使用 SqueezeNet、端点缩放至 256×448；它与 PSNR 都不替代身份或口型验收。
- 成对差值的 10,000 次 bootstrap 95% CI 必须整体在对应 ±0.5σ 范围内，才满足该指标等价条件。当前仅生成 HHHH，未计算新方案与它的等价结论。
- CLAP、Synchformer、人脸识别模型缺失，仍标缺失。人工 A/B 独立音频文件、无声并排及 GSB 模板先提供真实 HHHH 重复对照；完整 16×3 方法盲测在阶段 3 有真实候选后生成。
- 原路径 HHHH 与新增 event 包装在 P1 seed0 最终 latent 最大绝对差均为 0。原始重复与 frozen 16×3 的跨 seed 噪声底是不同证据。
- 16 张联系表已按每 prompt 的 3 seed × 8 时间点生成。文件入口 `stage1/contact_sheets/`，评测集 `eval_set.json`，指标 `stage1/metrics/`、`stage1/flow/`，噪声底 `noise_floor.md`。
- 功能观测工具已推送 GitHub `98ed1798`，只含功能和说明，不含测试。所有阶段实际进展见 `STATUS.md`。
