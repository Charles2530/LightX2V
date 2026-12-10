# 阶段4异常与范围

- A首批正常退出；part2的SIGMA930在warmup精确AdaLN查表缺失（后缀算序1ulp差），没有该配置正式输出。修正task-local cache builder与online算序一致后重跑，原task_ctrl_part2.json非零退出保留。
- CPU评测watcher在3500秒等待到期前未收齐后四配置，原日志保留；ctrl_eval_retry.log从已落盘指标继续，没有重复生成视频。
- 全decoder FP8在proj_in的CUTLASS形状warmup失败，task_vae.json非零退出保留；没有报正式速度。核心block-only独立候选正常执行，不以失败路径静默回退掩盖。
- ffmpeg列有NVENC但实际缺libnvidia-encode.so.1，初始化失败；不报NVENC收益。
- B聚合保持最终latent相等但更慢，不合入默认。聚合wrapper显式compiler.disable，不能声称全部eager已消失或每函数编译都测过。
- 部分分析脚本在指标尚未齐时以partial产生中途报告；完整analyze_controls再次执行后才用于decision_v2。不是将缺失项当0或自动通过。
- 审查页自动验证数据匿名、相对媒体路径、CSV转义/保存/导航，但没有真实浏览器视觉或用户评分验收。
- 新的异步流式VAE/编码重叠未实现，已有SP2 tile-parallel不是本轮新功能。解码FP8存在数值差，实验开关默认false，人工质量未获批准。
- 续跑时复现publish_results.py第22行单引号字符串跨物理行导致SyntaxError；仅修复换行并格式化，A/B/C汇总已生成、上传并读回。旧失败回执不作为写入成功证据。
- 全仓pre-commit初次因共享目录ownership被Git拒绝；使用本次进程级safe.directory后通过，未更改全局Git信任列表。
- 流式解码为任务内独立候选，先完成七prompt全部RGB与编码AV载荷验证；完整请求确认单独批次，不把局部replay加速外推成整请求收益。
- 首次流式完整请求批次task_requests.json正常退出，AV latent及输出H.264/AAC载荷验证相等，但收尾前约2.55秒的一次nvidia-smi查询超时，形成3.0245秒采样间隔。resource_check_requests.json判定unverified；该批性能不采纳为正式结果。原始数据完整保留，使用stream_requests_sp1_retry及独立watch/task重新确认，不放宽2秒查询/3秒间隔规则。
- 完整请求retry再次在guard end前2.18秒出现唯一一次nvidia-smi查询超时，其余区间未见外来PID。两批耗时均不采纳。第三批改为显式工作区间结束记录+4秒后侧采样期，解释器退出和GPU清理单独验证，原阈值不变；具体事先口径在preregister.md。
- 第三批scoped：工作区间gpu_watch check通过（765样本，无外来PID），guard退出0，GPU清理空闲已独立保存。解释器退出阶段仍有一次查询超时，全进程check保持失败原貌；报告仅按预先新增的工作区间采纳请求计时，不声称全进程监测无缺口。三批总18组完整请求输出H.264/AAC载荷相等，首两批耗时仍不采纳。
