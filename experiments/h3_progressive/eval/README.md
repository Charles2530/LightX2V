# H3 后续实验工具

所有命令从项目根目录执行。推理用 `.venv_h3_runtime/bin/python`；质量评测复用
`/mnt/afs_1/charles/envs/vbench/bin/python`，新增依赖仅安装到项目
`runtime/h3_eval/overlay`，模型缓存位于 `runtime/h3_eval/torch_cache`。

- `freeze_set.py` 仅首次创建 `eval_set.json`；再次运行只验证输入图未变化。
- `run_stage1.py --mode suite --output ...` 加载一次模型，按 prompt 预热后串行生成
  seed 0/1/2 的 HHHH。每条保留独立 MP4、最终 latent、音频轨迹与实际 CUDA event。
  同 seed 原路径／事件包装的重复比较先通过才继续。`--mode floor` 测 P1 五档固定画布。
- `hardware_transfer.py` 只在两卡空闲时运行，串行测两卡 1 GiB pinned H2D。
- `metrics.py --baseline ... --output ...` 使用完整 4 fps 一致性和 16 帧图像质量、
  LUFS、4×过采样峰值、端点 LPIPS/PSNR。已完成文件自动跳过；新增样本完成后可增量运行。
  可选 `--candidate ...` 对匹配 `(prompt,seed)` 计算 LPIPS 偏离度。
- `flow_warp.py --baseline ... --output ... --device cpu` 在 224×392 上用本地
  RAFT-small、12 iterations，计算双向流一致性 mask 下的 warping RGB MAE。
- `paired_stats.py` 提供成对 bootstrap 与 prompt 内三 seed 噪声底。
  方向由调用者明确指定；LUFS 原值本身没有“越高越好”的质量含义。
- `check_split.py <train.txt/json>` 检查 NFKC、空白、大小写归一化后的评测泄漏。
  不声称检查语义重复；训练 prompt 仍需人工审核。
- `blind_materials.py --baseline ... --candidate ... --output ...` 要求真实的第二组样本，
  生成独立带音频 A/B、无声并排视频、GSB 表；密钥放在独立 `blind_keys` 目录。
  `contact_sheets` 按 prompt 输出 8 个时间点、各配置/seed 的 PNG。
- `profile_stage2.py --sp 1|2 --output ...` 在真实 LLHH050 轨迹上分 rank 采集；
  先真实模型预热，再 profiler warmup 和 active 请求。`--shapes` 另做形状诊断，
  不把 profiler 时间作为正式速度。双卡必须由 `python -m torch.distributed.run` 启动。
- `report_stage1.py` 和 `update_status.py` 只从真实落盘结果汇总，不将计划行当完成。

正式请求资源协议为前后两次有超时查询；边界未知、边界冲突、超时分别记录。
这不是连续独占监测。每个 batch 使用现有 `run_progressive_guarded.py` 设定小于一小时
的期限，保留根 PID、启动身份、命令、起止和退出状态。失败记录不删改。

阶段 1 仅生成 HHHH 和不同固定网格的成本样本；阶段 2 的 LLHH 仅用于瓶颈剖析，
没有新的质量或默认配置选择。人工 GSB、CLAP、DeSync、身份模型缺口不能用其他统计替代。
