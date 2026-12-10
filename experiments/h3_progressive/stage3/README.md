# 阶段3实际执行入口

- `run_experiment.py` 复用冻结16×3输入、原模型和请求观测工具。每个进程先做实际HHHH同seed对阶段1latent一致性检查；同形状完整预热后正式生成，另一GPU保持空闲。原始视频、最终latent、每步事件和音频轨迹写入同一输入目录。
- `variants.json` 为7个初筛候选。`screen` 子集固定T01/T03/T04/I01/I02/F01/F05×seed0。每个GPU batch由现有 `tools/h3_5090/run_progressive_guarded.py` 设置3500秒期限，退出/失败保留。
- `eval_ready.py` 在CPU复用阶段1指标、4 fps RAFT，只有配置实际样本齐全才写done。它不调度GPU。每次评测结果有独立日志，不并发修改同一个结果文件。
- `report.py` 同时输出原单位、sigma差、成对bootstrap CI与资源口径。`select_screen.py` 用预先说明的多指标字典序作探索性选择，不称质量通过；全集会复用筛选样本，需披露选择影响。
- `audio_analysis.py` 定位每步音频偏离；`check_audio_replay.py` 在实际回放结果齐全后判断是否停止B/C/D。HHH/HH不是同一时间网格，最近sigma对齐只作诊断。
- `prepare_ablations.py` 在选定方案上单项生成回放、sigma bump、bilinear+blur、全图VAE条件等配置。涉及off-grid时间时，`extended_cache.py` 调用原AdaLN builder按真实sigma重建精确表，不做表插值。
- `batch_full.py` 串行按入选配置跑16×3，每配置独立有界GPU batch，绝不在另一GPU同时跑独立推理。
- `compare_final.py` 输出与HHHH、同速HHH/HH的成对CI、类别表和decision初稿。人工GSB未回收以及CLAP/DeSync/身份缺失，都不能记通过。
- `final_materials.py` 输出候选对HHHH和同速对手的两套A/B（各48对）、独立音频MP4、无声并排以及GSB空表。密钥移到 `stage3/blind_keys`，不在审查目录。
- `publish.py` 从真实完成表生成飞书小表和代表性完整原声视频，不上传占位视频。
- `validate_outputs.py` 检查冻结集身份、有限latent、帧数、尺寸和完整画音解码。这里只是结构有效性，不是质量认证。

所有推理命令从项目根目录运行。评测使用现有vbench Python与项目内overlay；不改当前Conda环境。训练仍须单独通过阶段4前向/反向与数值对齐。
