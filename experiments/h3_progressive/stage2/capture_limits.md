# 本轮采集边界与异常

- 单卡整段 Capture 进程正常退出，CPU 范围包含四个模型前向，但 GPU 活动只覆盖到低阶段后半。高阶段没有相关 GPU 事件，不能解释为高阶段零开销。
- 已生成的单卡低阶段范围可用于局部诊断；高阶段必须缩小采集范围补证。原 trace、session、命令和退出状态保留在 `sp1_clean/`。
- 原双卡整段采集在发现上述覆盖问题后主动中断，未用于性能结论。`task_sp2.json` 记录非零退出；原因在 `sp2_stop_reason.json`，不当作模型数值失败。
- 后续改用 `profile_selected_step.py`，每个 profiler session 只接受一个真实目标 step（warmup + active），低步、高步、clean、shape-debug 分目录。同一模型进程的其他前向不受 profiler 采样，减少事件容量压力。
- 诊断 profiler 延迟与正式 CUDA event 延迟分开。不承诺由 record_shapes 自动获得 compiled 内部的 shape/FLOPs；没有同次统计的计算量字段留空。

- 再次核对 Capture 的 scheduler 后发现，`warmup=1` 在目标调用结束后会全局激活 profiler，目标之间的其余去噪步仍被记录；仅包装单个目标函数不足以限制 trace 体积。首个逐步双卡准备因此主动中断。改为同进程完整模型预热后 `warmup=0,count=1`，在目标前向内启动、返回后立即导出，其他步不进入 active 窗口。显式预热与该零等待采集安排都写入 session。
