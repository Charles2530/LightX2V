# H3 上下文饱和直接证据，2026-11-30

当前结果支持参考图和同帧空间邻居帮助部分 token 提前稳定；音频与相邻帧的作用有任务差异，尚不能把“所有早定型都由上下文信息充足导致”作为统一结论。

- 配置：spec-h3，四步 H3 baseline，FP8 Turbo-SLA 合并 DiT、90% Sage2 稀疏注意力、patch Linear、LightVAE，Euler，video/audio shift 6/3；token_saturation、oracle、feature caching、渐进分辨率均关闭。
- 三场景：T04_TEXT（243 帧）、I02_FACE（192 帧）、F01_CLAP（124 帧），seed 0，1344×768。每次模型推理均单张 RTX 5090；两张空闲 GPU 分担独立任务，未使用 SP。
- 飞书目标为论文计划v2第一部分第3小节末尾引用块之后。实验1、2已插入。实验3旧激活版本已标记暂停采用，更正版等待确认替换；原有正文未改。

| 场景 | V1 / V2 / V3 | V2 与 d23 相关 |
|---|---|---:|
| T04 | 0.12425 / 0.05079 / 0.01936 | 0.338 |
| I02 | 0.05001 / 0.02198 / 0.01335 | 0.517 |
| F01 | 0.03726 / 0.02055 / 0.01441 | 0.645 |

- 观察：每场景每个分叉点8个分支，72个分支终态。V是无偏协方差迹，按dense终态token范数中位数平方归一，排除条件行、音频、文本。像素差用32×32灰度块，按H3真实时间支持1/4/4/4/4对齐latent，相关不使用空间或时间平均代替逐token计算。所有dense hook输出与无hook的像素/音频完全相同。
- 文字区域33.39%属于d23前25%、V2后25%；人脸嘴部没有发现小差高V集中现象。V与相邻步差提供不同信息，但V也受重新加噪与剩余前向次数影响。
- 代表分支16帧MUSIQ：T04 dense63.88，k1/k2/k3为69.14/64.28/64.35；I02 dense74.09，74.14/74.11/74.19；F01 dense69.35，69.83/69.25/68.74。未触发改用单次重新加噪的质量门，也未触发相关>0.95停止门。

| 第2步干预 | T04 | I02 | F01 |
|---|---:|---:|---:|
| 音频，全图G | -0.00053 | +0.00134 | -0.00213 |
| 去参考，全图G | — | +0.01536 | +0.00945 |
| 空间邻居，背景探针G | +0.04805 | +0.03702 | +0.04350 |
| 前后帧，背景探针G | -0.01007 | -0.00226 | +0.00047 |

- 观察：正常和干预组使用配对未来噪声，正常8分支与实验1逐元素一致。每场景16探针的环同时干预、中心不动；结果含不同探针间可能的全局传播。空间探针均值均为正，时间探针无统一正增益。
- I02嘴部音频G=+0.00851，F01手部=-0.00314；这三任务的音频是联合生成，干预是全部音频行换纯噪声、音频sigma固定1，不能等同于移除已知干净驱动音频。
- 去参考同时移除Qwen视觉条件和关键帧latent，保留第2步分叉输入中已经包含的历史参考信息。F01早/晚定型区G=+0.01272/+0.00071，I02=+0.01332/+0.02052。

实验3最终版使用原编译图中的注意力自定义算子CUDA入口记录Q/K/V，三个场景第2步草稿与基线逐元素相同。每场景4096 query、4层，全部key的无稀疏FP32 softmax和输出投影贡献；先跨头相加再取范数，保留跨头抵消。向量范数通过Gram矩阵精确等价计算，并用直接展开核验。

| 最终来源占比 | 早定型 | 晚定型 |
|---|---:|---:|
| I02参考图 | 4.25% | 2.91% |
| F01参考图 | 7.28% | 4.97% |

- 观察：其他帧占58.89%–78.08%，类别也含最多key；两组组成相似。I02嘴部音频0.38%，背景0.64%；T04文字0.42%，F01手部0.12%。范数占比小和干预增益大可以同时发生，不能互相替代。
- 与原动机的分歧：文字并非始终依赖自身，空间邻居干预同样提高其方差；嘴部小差高V与音频占比占优均未出现；相邻帧增益有负值。支持把当前实证先聚焦参考图与空间邻居，再去已知驱动音频任务检验音频假设。

复现入口与产物均在本目录：

- `run_branches.py`：dense记录和N8随机续采；`analyze_uncertainty.py`、`figure_uncertainty.py`：逐token统计及热图。
- `run_interventions.py`：四类干预；`analyze_context.py`、`figure_context.py`：G统计与图。
- `capture_sources.py`：保留原编译图的只读采集；`replay_sources.py`：精确FP32归因；`analyze_sources.py`、`figure_sources.py`：来源统计与图。
- `config.json`、`metadata.json`、`repository_readonly_manifest.json`：模型环境和代码快照；`scientific_verification.json`、`verification.json`：数值与解码验收。
- 每场景目录保存dense每步x_t、x0、sigma、24个分支终态、干预分支、完整音视频、QKV与输出投影；`analysis/`保存JSON/CSV/NPZ，`assets/`保存PNG/PDF/SVG。
- `issues.md`记录外部脚本问题。实验3初版关编译采集有较大轨迹差，已经作废；最终结论只使用`*_native_*`日志及当前`sources/`中重新采集的数据。

```bash
CUDA_VISIBLE_DEVICES=0 MASTER_PORT=29682 /mnt/afs_1/charles/codes/5090/LightX2V-main/.venv_h3_runtime/bin/python run_branches.py --ids T04_TEXT I02_FACE F01_CLAP --n 8
CUDA_VISIBLE_DEVICES=0 MASTER_PORT=29682 /mnt/afs_1/charles/codes/5090/LightX2V-main/.venv_h3_runtime/bin/python run_interventions.py --ids T04_TEXT I02_FACE F01_CLAP
CUDA_VISIBLE_DEVICES=0 MASTER_PORT=29682 /mnt/afs_1/charles/codes/5090/LightX2V-main/.venv_h3_runtime/bin/python capture_sources.py --ids T04_TEXT I02_FACE F01_CLAP
CUDA_VISIBLE_DEVICES=0 /mnt/afs_1/charles/codes/5090/LightX2V-main/.venv_h3_runtime/bin/python replay_sources.py --ids T04_TEXT I02_FACE F01_CLAP
```

- 运行目录需为本实验目录；CPU分析与绘图使用 `/mnt/afs_1/charles/envs/vbench/bin/python`。脚本有分支产物复用逻辑；从零复现应使用空产物目录及同一配置/评测集，而不是混入其他版本的分支文件。
