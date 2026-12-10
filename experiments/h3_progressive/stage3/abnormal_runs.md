# 阶段3异常与重试

- FULLCOND首版在T2AV无图条件上也重建RoPE，不满足no-op控制，正常退出但整批标为无效消融，产物保留rejected_fullcond_initial，不参与补选。
- 修正后跨进程与旧screen仍有差异，不能唯一归因；同一模型进程匹配控制证实T2AV FULLCOND开/关最终video/audio完全相等。全集因此全部重新生成，不复用screen文件。
- 一次FULLCOND重试在无效树移动前启动，已主动停止并保留非零退出。实际修复批次是task_fullcond_fixed_retry.json。
- 全集LLHH050完成后，收尾opportunistic CPU评测进程时误停止自动接续的metrics子进程，full_eval_pipeline.log记录SIGTERM/非零退出；推理任务与所有MP4/latent不受影响。CPU评测从已落盘JSON断点恢复，重试日志full_eval_pipeline_retry.log。此异常不记为模型质量失败，也不删除原日志。
- 每次新代码路径都保存同seed HHHH对stage1最终latent不变性检查。编译/模型warmup/缓存生成单独记录，不并入正式时延。

- 全集仍在增长时做一次中途产物检查，固定expected64与实际66不匹配，部分审计退出；不是模型或媒体失败。最终审计仅在全部批次结束后以实际锁定总数执行，原日志full_validation_partial.log保留。

- 飞书全集视频分批上传遇到请求中断；每次恢复前先read --blocks回读目标，再沿原工具state续传。失败stderr及每次readback保留，不重复建表，不将未挂token的文件块称为完成。

- 最终回归首次用CUDA_VISIBLE_DEVICES为空运行，在仓库AI_DEVICE导入检查阶段退出，未执行测试；正常设备环境重跑53项通过。保留tests_final_cuda_hidden_import_failure.log和tests_final_retry.log，不当作数值回归失败。
