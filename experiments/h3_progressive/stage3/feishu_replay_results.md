#### 音频回放定位

- 单卡RTX5090，另一卡空闲；使用同形状完整预热、请求内CUDA event。资源只在前后边界观察，超时与竞争分开。n以表内实际完成的prompt×seed报告，解码成功不等于质量通过。
- 缺失CLAP／DeSync／身份指标仍为未验证。下方原声MP4直接嵌入单元格；完整各seed产物和盲测材料在本地stage3目录。

| 配置 | n | 请求均值 / s | DiT / s | 边界通过 | 对HHHH加速 | LUFS绝对偏离均值 |
|---|---|---:|---:|---|---:|---:|
| LLHH050_REPLAY | 7×1 | 21.431 | 15.236 | 7/7 | 1.43× | 2.551 |

| 配置 | 主体一致性差 / σ | 背景一致性差 / σ | MUSIQ差 / σ | 美学差 / σ |
|---|---:|---:|---:|---:|
| LLHH050_REPLAY | -7.641 | -3.986 | -2.072 | -1.144 |

- 标准化差使用阶段1prompt内seed标准差。这里四个指标越高越好，但不单靠均值判断等质；成对10k bootstrap CI见本地结果。子集筛选与全集复用存在选择影响，最终等质门槛仍待GSB回收。

| 配置 | P1完整原声 | 说话人脸完整原声 | 首尾帧拍手完整原声 |
|---|---|---|---|
| LLHH050_REPLAY | ![LLHH050_REPLAY T01_P1](audio_replay/LLHH050_REPLAY/T01_P1/seed_0/video.mp4) | ![LLHH050_REPLAY T03_FACE](audio_replay/LLHH050_REPLAY/T03_FACE/seed_0/video.mp4) | ![LLHH050_REPLAY F01_CLAP](audio_replay/LLHH050_REPLAY/F01_CLAP/seed_0/video.mp4) |

- 本地证据：`stage3/audio_replay_report/per_sample_sigma.csv`、`paired_summary.json`、`audio_states.json`。每个配置实际sigma、随机种子、来源和日志均保留；不是额外蒸馏模型。
