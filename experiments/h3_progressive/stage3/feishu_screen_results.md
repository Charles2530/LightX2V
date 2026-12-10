#### 七场景候选筛选

- 单卡RTX5090，另一卡空闲；使用同形状完整预热、请求内CUDA event。资源只在前后边界观察，超时与竞争分开。n以表内实际完成的prompt×seed报告，解码成功不等于质量通过。
- 缺失CLAP／DeSync／身份指标仍为未验证。下方原声MP4直接嵌入单元格；完整各seed产物和盲测材料在本地stage3目录。

| 配置 | n | 请求均值 / s | DiT / s | 边界通过 | 对HHHH加速 | LUFS绝对偏离均值 |
|---|---|---:|---:|---|---:|---:|
| HH | 7×1 | 18.237 | 12.189 | 7/7 | 1.68× | 3.206 |
| HHH | 7×1 | 24.323 | 18.324 | 7/7 | 1.26× | 1.743 |
| L0375L050HH | 7×1 | 20.668 | 14.599 | 7/7 | 1.48× | 6.066 |
| LLHH0375 | 7×1 | 20.175 | 14.072 | 7/7 | 1.51× | 6.543 |
| LLHH050 | 7×1 | 21.289 | 15.190 | 7/7 | 1.44× | 5.747 |
| LLHH050FRESH | 7×1 | 21.387 | 15.181 | 7/7 | 1.43× | 5.586 |
| LLLH050 | 7×1 | 16.710 | 10.586 | 7/7 | 1.83× | 7.041 |

| 配置 | 主体一致性差 / σ | 背景一致性差 / σ | MUSIQ差 / σ | 美学差 / σ |
|---|---:|---:|---:|---:|
| HH | -0.328 | -0.123 | -0.933 | -0.301 |
| HHH | 0.132 | -0.483 | -0.195 | 0.175 |
| L0375L050HH | -9.656 | -4.755 | -1.011 | -0.833 |
| LLHH0375 | -20.956 | -7.798 | -1.907 | -2.829 |
| LLHH050 | -7.057 | -3.858 | -1.636 | -2.128 |
| LLHH050FRESH | -7.219 | -4.317 | -1.149 | -0.886 |
| LLLH050 | -7.788 | -4.191 | -3.367 | -6.519 |

- 标准化差使用阶段1prompt内seed标准差。这里四个指标越高越好，但不单靠均值判断等质；成对10k bootstrap CI见本地结果。子集筛选与全集复用存在选择影响，最终等质门槛仍待GSB回收。

| 配置 | P1完整原声 | 说话人脸完整原声 | 首尾帧拍手完整原声 |
|---|---|---|---|
| HH | ![HH T01_P1](screen/HH/T01_P1/seed_0/video.mp4) | ![HH T03_FACE](screen/HH/T03_FACE/seed_0/video.mp4) | ![HH F01_CLAP](screen/HH/F01_CLAP/seed_0/video.mp4) |
| HHH | ![HHH T01_P1](screen/HHH/T01_P1/seed_0/video.mp4) | ![HHH T03_FACE](screen/HHH/T03_FACE/seed_0/video.mp4) | ![HHH F01_CLAP](screen/HHH/F01_CLAP/seed_0/video.mp4) |
| L0375L050HH | ![L0375L050HH T01_P1](screen/L0375L050HH/T01_P1/seed_0/video.mp4) | ![L0375L050HH T03_FACE](screen/L0375L050HH/T03_FACE/seed_0/video.mp4) | ![L0375L050HH F01_CLAP](screen/L0375L050HH/F01_CLAP/seed_0/video.mp4) |
| LLHH0375 | ![LLHH0375 T01_P1](screen/LLHH0375/T01_P1/seed_0/video.mp4) | ![LLHH0375 T03_FACE](screen/LLHH0375/T03_FACE/seed_0/video.mp4) | ![LLHH0375 F01_CLAP](screen/LLHH0375/F01_CLAP/seed_0/video.mp4) |
| LLHH050 | ![LLHH050 T01_P1](screen/LLHH050/T01_P1/seed_0/video.mp4) | ![LLHH050 T03_FACE](screen/LLHH050/T03_FACE/seed_0/video.mp4) | ![LLHH050 F01_CLAP](screen/LLHH050/F01_CLAP/seed_0/video.mp4) |
| LLHH050FRESH | ![LLHH050FRESH T01_P1](screen/LLHH050FRESH/T01_P1/seed_0/video.mp4) | ![LLHH050FRESH T03_FACE](screen/LLHH050FRESH/T03_FACE/seed_0/video.mp4) | ![LLHH050FRESH F01_CLAP](screen/LLHH050FRESH/F01_CLAP/seed_0/video.mp4) |
| LLLH050 | ![LLLH050 T01_P1](screen/LLLH050/T01_P1/seed_0/video.mp4) | ![LLLH050 T03_FACE](screen/LLLH050/T03_FACE/seed_0/video.mp4) | ![LLLH050 F01_CLAP](screen/LLLH050/F01_CLAP/seed_0/video.mp4) |

- 本地证据：`stage3/screen_report/per_sample_sigma.csv`、`paired_summary.json`、`audio_states.json`。每个配置实际sigma、随机种子、来源和日志均保留；不是额外蒸馏模型。
