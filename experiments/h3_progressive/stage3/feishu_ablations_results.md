#### 视频侧单项消融

- 单卡RTX5090，另一卡空闲；使用同形状完整预热、请求内CUDA event。资源只在前后边界观察，超时与竞争分开。n以表内实际完成的prompt×seed报告，解码成功不等于质量通过。
- 缺失CLAP／DeSync／身份指标仍为未验证。下方原声MP4直接嵌入单元格；完整各seed产物和盲测材料在本地stage3目录。

| 配置 | n | 请求均值 / s | DiT / s | 边界通过 | 对HHHH加速 | LUFS绝对偏离均值 |
|---|---|---:|---:|---|---:|---:|
| LLHH050_BLUR | 7×1 | 21.197 | 15.180 | 7/7 | 1.44× | 5.327 |
| LLHH050_BUMP005 | 7×1 | 21.257 | 15.170 | 7/7 | 1.44× | 5.312 |
| LLHH050_BUMP010 | 7×1 | 21.295 | 15.235 | 7/7 | 1.43× | 5.384 |
| LLHH050_FULLCOND | 7×1 | 21.374 | 15.254 | 7/7 | 1.43× | 3.647 |

| 配置 | 主体一致性差 / σ | 背景一致性差 / σ | MUSIQ差 / σ | 美学差 / σ |
|---|---:|---:|---:|---:|
| LLHH050_BLUR | -10.117 | -4.929 | -2.656 | -2.063 |
| LLHH050_BUMP005 | -5.762 | -2.255 | -0.337 | 0.167 |
| LLHH050_BUMP010 | -3.426 | -0.879 | 0.478 | 0.869 |
| LLHH050_FULLCOND | -10.305 | -4.632 | -1.531 | -0.984 |

- 标准化差使用阶段1prompt内seed标准差。这里四个指标越高越好，但不单靠均值判断等质；成对10k bootstrap CI见本地结果。子集筛选与全集复用存在选择影响，最终等质门槛仍待GSB回收。

| 配置 | P1完整原声 | 说话人脸完整原声 | 首尾帧拍手完整原声 |
|---|---|---|---|
| LLHH050_BLUR | ![LLHH050_BLUR T01_P1](ablations/LLHH050_BLUR/T01_P1/seed_0/video.mp4) | ![LLHH050_BLUR T03_FACE](ablations/LLHH050_BLUR/T03_FACE/seed_0/video.mp4) | ![LLHH050_BLUR F01_CLAP](ablations/LLHH050_BLUR/F01_CLAP/seed_0/video.mp4) |
| LLHH050_BUMP005 | ![LLHH050_BUMP005 T01_P1](ablations/LLHH050_BUMP005/T01_P1/seed_0/video.mp4) | ![LLHH050_BUMP005 T03_FACE](ablations/LLHH050_BUMP005/T03_FACE/seed_0/video.mp4) | ![LLHH050_BUMP005 F01_CLAP](ablations/LLHH050_BUMP005/F01_CLAP/seed_0/video.mp4) |
| LLHH050_BUMP010 | ![LLHH050_BUMP010 T01_P1](ablations/LLHH050_BUMP010/T01_P1/seed_0/video.mp4) | ![LLHH050_BUMP010 T03_FACE](ablations/LLHH050_BUMP010/T03_FACE/seed_0/video.mp4) | ![LLHH050_BUMP010 F01_CLAP](ablations/LLHH050_BUMP010/F01_CLAP/seed_0/video.mp4) |
| LLHH050_FULLCOND | ![LLHH050_FULLCOND T01_P1](ablations/LLHH050_FULLCOND/T01_P1/seed_0/video.mp4) | ![LLHH050_FULLCOND T03_FACE](ablations/LLHH050_FULLCOND/T03_FACE/seed_0/video.mp4) | ![LLHH050_FULLCOND F01_CLAP](ablations/LLHH050_FULLCOND/F01_CLAP/seed_0/video.mp4) |

- 本地证据：`stage3/ablations_report/per_sample_sigma.csv`、`paired_summary.json`、`audio_states.json`。每个配置实际sigma、随机种子、来源和日志均保留；不是额外蒸馏模型。
