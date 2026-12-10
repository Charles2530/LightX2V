### C后续：VAE流式解码与编码重叠

七prompt×seed0，单卡RTX5090，覆盖243/192/124帧；每路径完整预热后交替测3次。沿原生空间tile、因果重叠、尾帧裁切，完成的chunk送独立CPU线程做ultrafast x264，队列上限2。

| 验证范围 | 结果 |
|---|---|
| 七条全部浮点RGB及uint8帧 | 与同精度串行路径逐元素一致，最大差0 |
| 21组回放视频 | H.264/AAC载荷、帧数、时长一致 |
| 解码到保存回放 | 1.087–1.182×，不含DiT和audio decode |

#### 完整请求确认

n=1prompt×seed0，单卡RTX5090，每配置预热+3次完整请求，取wall中位；含DiT、AV解码、CPU编码和保存。

| 路径 | 串行中位 / s | 流式中位 / s | 节省 |
|---|---:|---:|---:|
| HHHH | 37.121 | 36.699 | 1.14% |
| HH | 21.929 | 21.456 | 2.15% |

- 最终video/audio latent相对同批baseline逐元素一致；HHHH baseline另与冻结stage1相等。两组各三次输出H.264/AAC载荷相等。流式将视频decode延迟到save阶段，只比较完整请求wall，不用旧VAE分项冒充节省。
- 资源工作区间从guard启动到pipeline关闭、媒体全部写完和最终CUDA同步，765样本检查通过；之后4秒供取得后侧采样，guard正常退出、两卡回到空闲。解释器退出阶段仍有一次NVML查询超时，全进程检查保留失败，不能声称全进程无缺口。
- 前两批完整请求均因退出阶段监测缺口而不采纳性能；原始视频、指标和失败日志保留。第三批按新批次之前写明的工作区间口径确认，没有放宽查询超时或采样间隔阈值。
- 完整请求仅P1，SP2和FP8叠加未验证。候选保留在任务目录，不改生产默认。GSB尚未回收，门2结论不变，未训练。

| P1 HH原声完整输出 | 串行 | 流式 |
|---|---|---|
| seed0 | ![串行](stream_requests_sp1_scoped/HH_baseline/measured_0.mp4) | ![流式](stream_requests_sp1_scoped/HH_stream/measured_0.mp4) |

详细数据、复现及范围见stage4/vae/stream_followup/results.md、COMMANDS.md、resource_check_requests_scoped.json、cleanup_requests_scoped.json。
