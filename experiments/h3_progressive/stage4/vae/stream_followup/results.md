# VAE流式解码与x264编码重叠

单卡RTX5090，冻结7prompt×seed0的HH最终latent。逐clip沿用原生空间stitch、token_overlap2、frame_overlap5和尾帧裁切，完成的chunk经uint8/D2H后交给独立CPU编码线程，队列上限2。生产默认未启用。

## fp16解码到保存回放

每路径完整预热、3次交替测量；包含video decode、uint8/D2H、x264与音频mux，不含DiT、audio decode。PSNR=∞、LPIPS=0来自全部RGB完全一致，不是借助低分辨率采样估计。FP8时只相对同精度串行路径等价，不消除量化差异。

| 输入 | 帧数 | 串行 / s | 流式 / s | 加速 | float RGB相等 |
|---|---:|---:|---:|---:|---|
| T01_P1 | 243 | 6.537 | 5.533 | 1.182× | True |
| T03_FACE | 243 | 6.138 | 5.615 | 1.093× | True |
| T04_TEXT | 243 | 6.184 | 5.641 | 1.096× | True |
| I01_P5 | 192 | 4.879 | 4.458 | 1.094× | True |
| I02_FACE | 192 | 4.871 | 4.479 | 1.088× | True |
| F01_CLAP | 124 | 3.136 | 2.884 | 1.087× | True |
| F05_STATIC_FACE | 124 | 3.136 | 2.867 | 1.094× | True |

各3次输出H.264/AAC编码载荷与流时长均与串行路径一致；不是仅检查文件能打开。持续资源采样和批次结束检查见同目录watch/task/resource_check，离散采样不证明连续绝对独占。

## P1完整请求：stream_requests_sp1

n=1prompt×seed0，单卡RTX5090，各配置预热+3次请求。包含完整DiT、AV解码、保存，以wall中位比较；流式把视频解码推迟到保存阶段，不比较旧VAE region。资源检查通过=False，原因=unverified: sample ordering or coverage gap。本批性能不采纳为正式结果，下表仅保留原始耗时；数值/媒体证据单独有效。

| 配置 | 请求中位 / s | AV latent对baseline相等 |
|---|---:|---|
| HHHH_baseline | 37.134 | 参考 |
| HH_baseline | 22.112 | 参考 |
| HHHH_stream | 36.581 | True |
| HH_stream | 21.374 | True |

## P1完整请求：stream_requests_sp1_retry

n=1prompt×seed0，单卡RTX5090，各配置预热+3次请求。包含完整DiT、AV解码、保存，以wall中位比较；流式把视频解码推迟到保存阶段，不比较旧VAE region。资源检查通过=False，原因=unverified: failed or excessively slow sample。本批性能不采纳为正式结果，下表仅保留原始耗时；数值/媒体证据单独有效。

| 配置 | 请求中位 / s | AV latent对baseline相等 |
|---|---:|---|
| HHHH_baseline | 37.103 | 参考 |
| HH_baseline | 22.073 | 参考 |
| HHHH_stream | 36.509 | True |
| HH_stream | 21.360 | True |

## P1完整请求：stream_requests_sp1_scoped

n=1prompt×seed0，单卡RTX5090，各配置预热+3次请求。包含完整DiT、AV解码、保存，以wall中位比较；流式把视频解码推迟到保存阶段，不比较旧VAE region。资源检查通过=True，原因=no_conflict_observed。本批资源区间从guard启动至pipeline close、媒体全部写完和最终CUDA同步；之后4秒正常后侧采样，解释器退出单独验证。退出阶段仍有一次NVML查询超时，全进程资源check仍不通过，原始采样与结果保留；工作区间检查通过且guard退出0、GPU清理空闲，性能仅在上述明确区间采纳。

| 配置 | 请求中位 / s | AV latent对baseline相等 |
|---|---:|---|
| HHHH_baseline | 37.121 | 参考 |
| HH_baseline | 21.929 | 参考 |
| HHHH_stream | 36.699 | True |
| HH_stream | 21.456 | True |
