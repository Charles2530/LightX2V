# H3 渐进分辨率状态

阶段3的自动实验、统计与盲测材料已完成。当前自动证据倾向不通过免训练推荐门槛；`decision.md`仍是初稿，等用户回收GSB后定稿。没有启动修复LoRA训练。

## 本轮自动交付

- 冻结16 prompt×seed0/1/2（6 T2AV、5 I2AV、5 FL2AV）未改。全集5配置×48=240条重新生成，没有复用筛选视频；每配置48份图像/音频指标与48份4fps RAFT指标、最终AV latent和逐步音频状态齐全。
- 子集筛选7配置×7=49条；音频回放A7条；有效视频单项消融4×7=28条。原无效FULLCOND7条独立保留，不计有效消融。
- 所有240条正式全集请求的前后边界观察完整，无外来PID，查询超时0；单卡RTX5090串行，另一卡空闲。不宣称连续资源独占或CPU/存储完全隔离。
- 同seed HHHH对阶段1的最终video/audio latent始终逐元素相等，最大差均为0。53项回归通过，全仓pre-commit通过。
- 样本/媒体/有限数值检查均通过，但不等于画质、音质或同步通过。实际命令和退出记录见`stage3/COMMANDS.md`、`execution_records.json`。

| 全集配置 | n | 请求均值 / s | DiT均值 / s | 同速对手 |
|---|---|---:|---:|---|
| HHH | 16×3 | 23.828 | 17.892 | 步数基线 |
| HH | 16×3 | 17.867 | 11.935 | 步数基线 |
| LLHH050 | 16×3 | 20.855 | 14.861 | HHH |
| LLHH050_BUMP010 | 16×3 | 20.802 | 14.857 | HHH |
| LLLH050 | 16×3 | 16.307 | 10.347 | HH |

三种渐进相对HHH/HH速度优势约14%/14.5%/9.6%，但按阶段1±0.5σ和10k成对CI，可判断的自动非劣指标分别仅1/12、2/12、0/12通过。多项一致性、端点保真和音频偏离不满足条件；不把速度优势自动解释为“部分通过、可以训练”。逐类别/任务的原单位差、σ差和CI见`stage3/paired_results.csv`、`category_results.csv`、`category_speed.md`。

## 音频定位与单项消融

- 回放A在每个低步后把音频替为HHHH同索引状态，切换时逐元素一致；仍3/7样本最终LUFS偏离超过0.5σ（约2.34LU）。按预先固定规则停止B/C/D，不把未执行项记失败。高步对不同视频轨迹的响应也会影响音频；latent/RMS/LUFS不能替代语义音质与同步。
- 视频单项消融为请求sigma+0.05/+0.10、bilinear+Gaussian、全图VAE条件。BUMP010被补选全集；为保持单调，实际切换σ约0.946368、实际抬升约0.089226，不是精确未裁剪+0.10；剩余后缀同步缩放，AdaLN按真实时间对精确重建。
- FULLCOND首批T2AV误重建RoPE，已标无效并保留。修复后独立批次与旧screen仍有差异，来源不唯一；同模型进程匹配开/关控制完全相等。全集按最终实现全部重新生成，不混用迭代中screen输出。
- 筛选输入仍被包含在全集内，存在选择重用影响；按(prompt,seed)bootstrap也不能保证同prompt多seed独立。CI属于本数据集的自动证据，不外推普遍等质。

## 用户审查与决策门

- `stage3/blind_review/`有6套×48对=288对：三种渐进分别对HHHH和同速HHH/HH。每对独立原声A/B和无声并排，GSB表均为空，未填任何人工结果。
- GSB填写B相对A的画质/音频/同步G/S/B；密钥单独存`stage3/blind_keys/`，审查时不查看。解盲后再按候选侧计算Bad率，不能直接把表中B项数当候选Bad率。
- `stage3/contact_sheets_full/`有16张8时间点、各配置/seed联系表；子集7张联系表另存。人工GSB未回收，CLAP、DeSync、人脸身份无本地权重，均为未验证，不算通过。
- 当前自动证据不支持推荐免训练方案替代同速少步基线；不自动进入训练。人工回收后定稿，若免训练门槛不通过，训练是否继续交由用户决定；阶段4真实可反传FP8/FSDP前后向数值对齐仍未完成。

## 同步、源码和边界

- 飞书读回版本395，累计353个完整视频文件块，全部有token且位于表格单元格内；其中本轮五组全集240段。上传中断均先读回，再按原state续传，没有重建重复表。
- 本轮功能提交`cf6706b3`，T2AV条件no-op修正`f49c85ec`，均已推送GitHub main，不含测试文件。默认HHHH与原单lift关闭消融路径保持数值不变。
- 保留异常：FULLCOND无效首批、一次启动顺序重试、CPU指标误中断后恢复、中途数量审计、隐藏CUDA导致测试导入失败；见`stage3/abnormal_runs.md`。正常环境重跑53项测试通过。
- 本轮单卡日志没有观测到recompile_limit/eager回退消息，不据此声称编译完全覆盖；阶段2SP2原guard/eager回退记录仍保留。
- 可选阶段2b仅CPU比较既有P1 latent；rank0方案并非逐位等同单卡，不能把一个样本数值接近直接当质量结论。没有在主线单卡期间运行新的SP2任务，也未实现/宣称SP2通信合并收益。

## 前两阶段保留事实

- 阶段1：48个HHHH基线、噪声底、五档网格15次测量、两卡H2D完整。1.0/0.75/0.5/0.375/0.25网格单步约7.504/4.054/1.760/1.031/0.489秒；0.5未接近最小成本，旧1.6秒才测LLLH的限制已撤销。
- 阶段2：单/双卡低高步时间线、通信和编译缺口已记录；默认关闭的rank0低步调度在P1降低SP2 LLHH请求约6.58%，但有数值差，不作为质量等价证据。
- 理论MAC、H2D字节/带宽下限、profiler覆盖和正式请求CUDA event分别报告，不混为实测加速。旧单seed实验只作历史，不替代本轮全集结论。

## 阶段4 v3进展

A为前置：补既有全集CI、防少动/模糊指标与分离对照。B/SP2与A正式计时错峰；CPU分析和网页可同时进行。训练未获门2许可，不启动。预先规则在stage4/preregister.md，写在新结果前。

- 6配置×48=288段新增清晰度/运动量结果已完成288/288。逐帧native Laplacian/FFT，4fps真实RAFT平均幅值；warp error未冒充运动量。HHHH seed噪声底追加noise_floor.md。
- 既有HH对HHHH全量四项差约subject−0.35σ/background+0.29σ/MUSIQ−1.50σ/aesthetic−0.64σ。并非全部≥−1σ；HH Laplacian CI约[−1.64σ,−1.02σ]且背景一致性均值高，触发预先防模糊警示。这不等于已判人工质量，门2自动关闭条件尚不成立。
- 新分离对照均单卡串行、另一卡空闲；前后边界不等于连续独占。suffix噪声/audio初始化的混杂和0.97/0.99向上重噪均明确记录；不改HHHH默认。

| 分离配置 | 已完成n | 边界通过 | 超时 |
|---|---:|---:|---:|
| BUMP_MATCH | 7 | 7 | 0 |
| CTRL_SUFFIX | 7 | 7 | 0 |
| CTRL_ZERO | 7 | 7 | 0 |
| HH | 7 | 7 | 0 |
| MOTION_ONLY2 | 7 | 7 | 0 |
| MOTION_ONLY4 | 7 | 7 | 0 |
| SIGMA900 | 7 | 7 | 0 |
| SIGMA930 | 7 | 7 | 0 |
| SIGMA946 | 7 | 7 | 0 |
| SIGMA970 | 7 | 7 | 0 |
| SIGMA990 | 7 | 7 | 0 |
| SIGNAL_ZERO | 7 | 7 | 0 |

- GSB优先审stage4/review/priority_01/index.html（HH对HHHH48对）。priority_02是BUMP010对HH备用，密钥单独stage4/review_keys，不在网页中。HTML提供匿名两播放器、B相对A的单选、CSV导出/恢复，不填虚假人工结果。
- 当前没有人工GSB，CLAP/DeSync/身份仍缺失；决策门2不能据自动速度提前关闭路线或进入训练。

- CTRL_SUFFIX对BUMP_MATCH主体/背景非劣=False；sigma扫描MUSIQ不满足预定单调条件，未触发全集扩展门。完整结果见controls.md和control_gate.json。

### B：SP2通信聚合

P1 seed0，2×RTX5090，每配置预热+3次完整请求；旧批次仅前后边界观察。

| 配置 | 请求中位 / s |
|---|---:|
| HHHH_legacy | 21.441 |
| HHHH_merged | 24.953 |
| HH_legacy | 12.963 |
| HH_merged | 14.619 |

P1合并路径最终AV latent与legacy逐元素一致，但更慢，保留任务内候选。五prompt SP2相对单卡HH并非逐元素一致；数值与编译限制见stage4/sp2/results.md。

### C：LightVAE核心FP8

P1 seed0，各配置预热+3次完整请求；单卡/SP2独立批次、前后边界观察。

| 硬件 | 配置 | 请求中位 / s |
|---|---|---:|
| 1xRTX5090 | HHHH_baseline | 37.069 |
| 1xRTX5090 | HH_baseline | 21.989 |
| 1xRTX5090 | HHHH_fp8blocks | 34.324 |
| 1xRTX5090 | HH_fp8blocks | 19.189 |
| 2xRTX5090 | HHHH_baseline | 21.675 |
| 2xRTX5090 | HH_baseline | 12.979 |
| 2xRTX5090 | HHHH_fp8blocks | 20.382 |
| 2xRTX5090 | HH_fp8blocks | 11.669 |

DiT最终AV latent相对各自baseline逐元素一致；七prompt×seed0解码RGB有差异（LPIPS约0.00034–0.00097），cr_vae_fp8_blocks默认false。完整replay、请求、失败与NVENC不可用事实见vae_breakdown.md。

### 流式解码与编码重叠：fp16

单卡RTX5090，7prompt×seed0，各路径预热+3次，计时范围为视频解码、uint8/D2H与x264/mux，不含DiT或audio decode。

| 输入 | 帧数 | 串行中位 / s | 流式中位 / s | 浮点RGB相等 |
|---|---:|---:|---:|---|
| T01_P1 | 243 | 6.537 | 5.533 | True |
| T03_FACE | 243 | 6.138 | 5.615 | True |
| T04_TEXT | 243 | 6.184 | 5.641 | True |
| I01_P5 | 192 | 4.879 | 4.458 | True |
| I02_FACE | 192 | 4.871 | 4.479 | True |
| F01_CLAP | 124 | 3.136 | 2.884 | True |
| F05_STATIC_FACE | 124 | 3.136 | 2.867 | True |

流式相对同精度串行路径比较，不能把FP8的量化差异记作消失。持续资源采样、检查结果与原始记录在stage4/vae/stream_followup，整请求收益须另测。

### 流式完整请求：stream_requests_sp1

P1 seed0，单卡RTX5090，各配置预热+3次完整请求。仅比较整请求wall，视频decode延迟至save。资源检查通过=False。本批性能不采纳为正式结果，下表仅留原始记录。

| 配置 | 请求中位 / s |
|---|---:|
| HHHH_baseline | 37.134 |
| HH_baseline | 22.112 |
| HHHH_stream | 36.581 |
| HH_stream | 21.374 |

最终AV latent、输出AV载荷和资源验证见stage4/vae/stream_followup/results.md与原始JSON。流式仅有单卡确认，SP2与FP8叠加未测，保留任务内候选。

### 流式完整请求：stream_requests_sp1_retry

P1 seed0，单卡RTX5090，各配置预热+3次完整请求。仅比较整请求wall，视频decode延迟至save。资源检查通过=False。本批性能不采纳为正式结果，下表仅留原始记录。

| 配置 | 请求中位 / s |
|---|---:|
| HHHH_baseline | 37.103 |
| HH_baseline | 22.073 |
| HHHH_stream | 36.509 |
| HH_stream | 21.360 |

最终AV latent、输出AV载荷和资源验证见stage4/vae/stream_followup/results.md与原始JSON。流式仅有单卡确认，SP2与FP8叠加未测，保留任务内候选。

### 流式完整请求：stream_requests_sp1_scoped

P1 seed0，单卡RTX5090，各配置预热+3次完整请求。仅比较整请求wall，视频decode延迟至save。资源检查通过=True。

| 配置 | 请求中位 / s |
|---|---:|
| HHHH_baseline | 37.121 |
| HH_baseline | 21.929 |
| HHHH_stream | 36.699 |
| HH_stream | 21.456 |

最终AV latent、输出AV载荷和资源验证见stage4/vae/stream_followup/results.md与原始JSON。流式仅有单卡确认，SP2与FP8叠加未测，保留任务内候选。

- 本轮流式结果飞书已成功续传并读回至版本405，新增2个视频文件块均有token；原上传中断通过相同进度续传，未重复正文。全仓pre-commit与本次脚本Ruff检查通过，GPU任务及监控均已退出，两卡空闲。

## 阶段 5 最终结果（2026-11-26）

E：八配置 × 七条筛选全部未过预注册门，HHH_t 按固定距离进入 48 条全集作反例。48/48 生成及质量、光流、清晰度统计完成，实际音视频 σ 精确审计通过，资源 clear2362/cleanup0。对旧 HHH 六项主要指标全部非劣，但请求均值 23.862180 秒，对旧 HHH 23.828180 秒的比值为 1.001427，未达 ≤0.8；48 对匿名 GSB 已生成、真实评分 0。门 3 未通过，正式训练保持 0。

F：HHHH/HH 各 48 对 FP16/FP8 解码与画质验收完成，10 个成对 CI 均在 ±0.25σ 内，最差 PSNR 50.0775 dB，LPIPS 0.000265–0.000982。单卡和 SP2 各 18 行完整请求完成、各六组全帧 float/uint8 等值、各十组编码 AV 载荷等值，资源 clear1625/1551、cleanup0。P1 单卡四步/两步组合中位 33.915/18.744 秒，较 FP16 降 8.4%/15.2%；SP2 为 20.692/12.098 秒，降 4.9%/8.0%，但比仅 FP8 慢 1.9%/3.5%。分类“可选”，默认未改。

SP2 流式按原生全局 tile 归属分配后恢复等值。正式 SP2 来源为 requests_sp2_case_local：同输入和步数相邻运行三种 decoder、独立预热，全部严格回归通过；旧 mode-major 混任务批次采样 latent 回归失败，速度全部拒绝，混合请求状态原因未唯一定位。细节见 stage5/vae_accept/SP2_DIAGNOSIS.md。GPU1 异常退出后无进程忙碌已通过 fresh CUDA context 数值同步探测恢复，未执行 PCI reset；后续两卡容量、干跑、最终请求均可运行，退出时两卡 0%/1MiB/P8。

G：150 个部署 QKV 及 300 个 dense 输入投影前向精确相等，BF16 代理 dX 相对 L2 最大 0；真实 124 帧 50 层训练 dense 与原生 dense 余弦全部 >0.999，最低 0.999174。50 条 124 帧 HH_c 轨迹与独立一条 243 帧轨迹内容审计通过；50 条共 7.4231 GiB，受监测恢复批排首编译 n36 均值 26.596 秒。N500/N2000 线性估算 3.694/14.776 小时、74.231/296.923 GiB；CPU 评测共享主机，不作双卡缩放。

两卡 FSDP2/全层 checkpoint/激活 CPU offload 下，124 帧 rank64 attention、rank64 全投影、rank128 attention 均完成 LR0 干跑，前后向及优化器为 80.545/80.832/84.125 秒。rank128 全投影及 243 帧最低档反向 OOM，未跑的更大 243 帧档不记为实测失败。rank64 attention 124 帧完成 LR0 一步 + LR1e−6 十步，共 11 次优化器干跑，loss/grad 全有限、LR0 分片不变、保存 416 张量适配器，未证明质量改善。

真实 F01 seed0 部署中 consumer 与 separate AV latent 精确相等；BF16 合并再 FP8 重量化相对动态加载的视频/音频 L2 差为 24.6%/23.1%，合并等值验收失败。正式训练 0，干跑仅覆盖首学生状态、首四步保持项与固定 AdaLN 时间表。完整矩阵、记录及命令见 stage5/train_prepare/train_feasibility.md。

人工 GSB 三个入口仍为 0，CLAP/DeSync/身份指标尚缺。五阶段主题汇总见 consolidated/report.md，包含 3 张实际统计图、15 个代表视频；远端清理状态以 consolidated/restructure_execution/result.json 为准。

五阶段飞书整理已完成并读回核对，版本 500；旧 283 个正文根块全部移除，仅保留新稿 79 根块/590 子块，15 个视频与 3 张图媒体完整。接口返回 status=succeeded，记录见 consolidated/restructure_execution/result.json；90 项测试及全仓 pre-commit 通过，最终两卡 0%/1MiB/P8。

## 新实验：最快 SP2 与高—低—高（执行中）

工作包 stage6/。读取当前两张RTX5090均空闲，暂无SP4硬件。预注册 stage6/preregister.md，任务A SP2窗口4、当前主线修正舍入FFN融合/核心FP8/ultrafast，任务B八个精确sigma候选。新HLH调度CPU10项通过；A_sp2_w4由本人guard独占运行，模型预热中出现unpack_qkv head_index编译limit8警告，保留日志，正式速度尚未产生。结果最终写用户新飞书ECGpwWNXLiXMP9kLZj2ctCg6n5d。

新实验进度：A SP2窗口4完成18条正式请求，P1 HHHH/HHH/HH中位19.670/15.702/11.492秒，九条代表视频齐。B同栈P1的11档warmup+3完成，资源clear2270；8候选HLLH约22.8/HMLH25.3/HMMH27.6/HLH21.1秒。当前B_screen生成8×6剩余样本，P1 seed0复用本轮计时输出。后接A独立通信profile，CPU评测等待全部GPU结束。

## 最新实验最终结果：SP2 最快版本与高—低—高（2026-11-26）

工作包 stage6/，中文总表见 stage6/REPORT.md。A：窗口4、当前主线修正舍入SwiGLU/FP8融合、核心FP8 VAE与ultrafast叠加，P1 HHHH/HHH/HH中位19.670/15.702/11.492秒，DiT16.647/12.557/8.413秒，RTF1.943/1.551/1.135。九条文字/人脸/拍手seed0代表视频已上传用户新飞书。当前仅2张物理5090，SP4窗口4/2/8未运行。

B：8组×7=56条生成、画质、光流及逐帧清晰度全齐；全部未过筛，不触发SP2候选复测或48全集。P1 HLLH050各bump约22.8秒、HMLH25.3、HMMH27.6、HLH各bump约21.1；四步候选对HHH主体下降2.2–8.6σ，HLH对HH下降6.8–8.2σ，LUFS绝对偏离0.68–1.35σ。完整Δσ、逐项门槛在table2_B.csv/screen_summary.json，selected_for_full=[]。

独立通信profile三种步数/两rank完成；明确关联all-to-all计数22400/16800/11200，GPU并集四步5.947/6.816秒、三步4.548/5.015、两步3.069/3.711，三步和两步每rank额外一个44–166ms SendRecv未归属且已单列。全部131个MP4全段AV解码无错误，清单video_manifest.csv。101项测试与全仓precommit通过；无OOM，全部任务退出，两GPU0%/1MiB/P8。异常及修法见abnormal_runs.md。

结果已追加用户新文档 ECGpwWNXLiXMP9kLZj2ctCg6n5d，读回版本34，原计划正文保留、新实验只出现一次、9视频媒体完整。validation_final.json保存最终核验。
