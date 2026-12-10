# 阶段5 F预注册

本规则在本阶段新FP8全集解码及叠加结果读取前写入。冻结16 prompt×seed0/1/2不变，分别回放stage1的HHHH与stage3/full/HH的48条最终AV latent，各48对，解码器为相同官方LightVAE。CUDA正式计时与E错峰。所有FP8差异相对同样latent的FP16解码，不能拿HH/HHHH采样差异或旧阶段结果替代。

## 解码质量

- 每条FP16/核心block FP8均独立解码，同一生产tile304×320、原空间overlap64、token_overlap2、frame_overlap5、token_drop3，compile保持既有设置。输入输出投影及敏感层保持原精度。
- 全部uint8 RGB帧计算PSNR及最大绝对差；LPIPS用16个固定区间中心RGB帧缩放256×448，SqueezeNet v0.1，不能冒充全分辨率全帧LPIPS。保存这些无压缩样本供核查，保留各自MP4。
- Laplacian在每个native uint8 RGB帧转换灰度后计算log(1+Laplacian variance)并平均；与旧HHHH噪声底用相同灰度归一化/ksize。
- MUSIQ与美学用16个区间中心帧，一致性用整段4fps、与既有eval/metrics.py同模型与公式；使用新生成的同条件FP16/FP8 MP4成对评测，不复用旧编码视频指标。
- 两套各48对分别报告四项画质及Laplacian的均差和10k成对bootstrap95%CI，以阶段1固定seed噪声σ归一化（Laplacian用stage4/anti_noise.json）。同时保留类别/任务分组。统计验收要求两套的全部五项画质CI都落入±0.25σ，且96条最差单条PSNR≥45dB。缺指标、缺配对或缺σ一律不算通过。同prompt多seed相关局限保留。
- 最差样本按PSNR升序及LPIPS降序列出，类别另表。盲测优先文字/人脸各至少一条，再按最差LPIPS补足5对；不假造评分，密钥独立review_keys。数据少于96对时只报告partial，不做默认判定。

## 叠加

同一真实模型进程比较FP16原路径、FP8串行、FP8+流式三个路径，先每配置完整预热。单卡/SP2分批；P1 seed0的HHHH与HH各3次，I01/F01各自HHHH与HH各1次，覆盖243/192/124帧。完整请求wall取各rank同步完成的最大值，报告每rank wall与峰值显存。仅以同批完整请求比较，视频decode延后到save时原VAE region不可等口径比较。

流式SP2以每个时间clip的原空间tiles分配到rank，在原顺序gather/stitch后做相同causal blend和tail crop。该路径为任务内候选，先与同精度原生SP2 decode核float/uint8全帧，未通过时单独报告冲突，不把单卡等值外推到SP2。各模式最终AV latent必须相对同SP基线逐元素一致；单卡HHHH另核stage1冻结latent。FP8+stream还需与FP8串行编码AV载荷相等。

## 资源及判定

复用gpu_watch与有3500秒期限的guard，先空闲采样后启动，测量中观察竞争/查询失败，工作完成后取得后侧采样，确认进程退出及GPU清理。性能/质量/资源分别报告。已知解释器退出会导致NVML超时，可使用事先声明的工作区间（guard启动至pipeline close、全部媒体写完、最终CUDA同步）+4秒正常后侧采样，解释器收尾检查独立保留；原始采样不可删除、不可放宽超时或采样间隔。

结论分类：统计及最低PSNR、数值、资源均完整通过时列“可以默认开启的候选”，仍单列未回收人工5对；没有完整统计或SP2未通过时列“可选/待验收”；明确统计失败或PSNR<45列“不通过”。默认开关不由本脚本修改；若后续批准默认改动则独立提交。CLAP/DeSync/身份及人工GSB缺失不能写成通过。
