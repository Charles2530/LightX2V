# 低阶段各 rank 本地计算的异常

在同一进程中，HHHH 与仅开启开关但不启用 changing_resolution 的 HHHH 逐元素相同，video/audio 最大绝对差均为0。四步中位请求分别为21.429/21.552秒；此处只有1 prompt×1 seed、3次请求。

LLHH050 原SP2中位请求17.642秒。各rank本地完整低网格方案生成首条视频后，最终video/audio的跨rank完全一致检查失败，任务非零退出。因为失败发生在三次请求收集完成前，不发布候选正式加速比。

原试验未把异常前的两rank最终tensor分别写盘，不能补造最大差值或确定是哪个数值环节导致。拒绝仅凭同seed推定两个独立量化前向逐位一致。

后续改为低阶段只由rank0计算，再广播video/audio预测；高阶段恢复原SP2。新方案须重新完整预热、检查跨rank状态、HHHH不变性和实际数值偏差。原失败日志与退出码保留在lowres_local.log、task_lowres_local.json，不覆盖。
