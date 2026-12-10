# H3 最快推理与高—低—高实验预注册

冻结16 prompt×seed0/1/2不变。筛选T01_P1/T03_FACE/T04_TEXT/I01_P5/I02_FACE/F01_CLAP/F05_STATIC_FACE，seed0。模型H3-20、Euler shift6/3、90%Sage2、patch Linear、修正BF16舍入FFN SwiGLU/FP8融合、LightVAE核心FP8、H264 ultrafast。旧HHHH/HHH/HH质量结果复用；P1速度同栈重测。

A：SP2窗口4，HHHH/HHH/HH；每档P1同进程预热1次+正式3次，最大rank完整完成wall取中位；T04_TEXT/I02_FACE/F01_CLAP各seed0视频。正式计时无torch profiler；另外独立诊断请求拆通信，通信与DiT存在重叠不相加。每MP4整段ffmpeg video+audio decode。当前仅2张空闲5090，SP4窗口4/2/8仅在同机4张空闲时运行。

B：HLLH050(1,.5,.5,1)及HLH050(1,.5,1)各bump0/.05/.10；HMLH(1,.75,.5,1)、HMMH075(1,.75,.75,1)各bump0。四步原FP32 video/audio数组按0,1,2,3,4取，三步按0,1,3,4取。仅末高步video sigma改为原0.666666687+bump；audio不改。每次几何切换用当前步更新前x0预测，降采样area、升采样bicubic，独立CPU RNG seed+104729逐次fresh noise；条件从原全画布同步area缩放，最后恢复原条件；audio全长，文本/RoPE保持原语义。联合AdaLN按实际sigma精确建立。

判据按7样本配对均值：四步候选相对HHH的主体/背景/美学/MUSIQ均≥−0.5σ且P1 DiT≤HHH；相对HH的Laplacian/FFT/MUSIQ均≥+0.5σ；平均逐样本LUFS绝对偏离HHHH≤0.5σ。HLH只比HH，清晰度（Laplacian和FFT）及MUSIQ≥+0.5σ、主体背景≥−0.5σ、P1请求≤1.15×HH，并保留LUFS≤0.5σ。阈值先冻结，不按结果调整。

全部候选P1预热1+3次中位。过筛候选SP2复测，并新生成48条全集，10000次成对bootstrap95%CI；不过筛不扩全集。质量用既有CPU指标/噪声底，运动报RAFT实际幅值及warp，LUFS同时报有符号Δσ和绝对偏离。保存所有异常及尝试，不填缺失值。

GPU正式计时串行，不并行heavyCPU评测；仅占空闲GPU，不改外来进程。复用stage5/run_batch.py的有界任务与gpu_watch。结果写本目录，最终飞书目标https://oi1te0vzc7x.feishu.cn/wiki/ECGpwWNXLiXMP9kLZj2ctCg6n5d?from=from_copylink。

DiT主表取每rank Run Dit every step的完整去噪步骤和（包含几何切换step_pre/post），再取rank最大；infer CUDA event另存作计算解释。筛选DiT判据统一用同栈该去噪口径。

复现补充：HLH清晰度按原文中两项指标Laplacian与FFT同时改善0.5σ判断；屏幕表各门逐项输出。Rope沿既有_set_grid修正patch取整后的纵横比，全网格时恢复原layout对象。单卡同栈基线的P1速度已完成后才读取候选结果。
