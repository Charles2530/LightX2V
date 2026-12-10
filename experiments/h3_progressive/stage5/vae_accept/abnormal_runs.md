- 首轮 CPU quality 错用推理 `.venv_h3_runtime` 解释器，8 个 shard 在导入 `clip` 时失败，未产生 quality 输出。保持现有环境，改用既有 `/mnt/afs_1/charles/envs/vbench/bin/python` 并保留首轮日志，不安装新依赖或切换 Conda。
- 第二次 CPU quality 用正确 vbench 解释器，但临时父进程创建 Popen 后退出，工具会话结束收尾了子进程，留下空日志与 0 个 quality。改为持久 exec 会话直接等待 shard0，另一个持久 cpu_batch.py 等待 shard1–7并保存退出码；不重复写相同 shard。
- 首个 SP2 叠加批次在 FP8 四步 P1 第一次正式请求保存完成后无进展，rank0 主线程等待、GPU0 空闲，rank1 GPU100%等待，已完成6行FP16结果保留；仅中断本批guard，随后gpu_watch在收尾出现查询失败，run_batch判性能无效。query_gpu_boundary有5秒超时，单纯NVML子进程等待不足以解释数分钟停滞。新目录保留完全相同collective逻辑，仅加rank阶段日志和SIGUSR1 faulthandler，用于确认实际等待位置后再修复。
- 首次 SP2 guard 被人工SIGINT及在线监测错误收尾后，task returncode 未完整落盘（null），全部SP2耗时不采纳；独立确认原两rank/torchrun/guard均已退出，GPU1为1MiB、无PID却100%/P0。retry在空闲门拒绝，未加载模型。遍历/proc设备fd无GPU1所有者，无不可访问PID；dmesg本次无Xid。仅尝试授权的GPU1 reset，驱动返回not supported/exit3。健康GPU0保持空闲，未重置其他设备。准确根因与SP2流式叠加仍待宿主恢复后定位。
- GPU1 用新 CUDA context 完成1024 ones→3x+1、sum4096与synchronize后恢复0%/P8；独立双rank all_reduce/all_gather_object/D2H/barrier均通过（collective_probe）。第二个正式重跑retry2再次在FP8 HHHH/P1 measured0后停止推进。SIGUSR1栈明确rank0已经进入pipeline.__exit__→destroy_process_group、rank1在下一repeat barrier；据此定位为rank0 body异常被非对称销毁阻塞遮住。中断本人guard，保留6行FP16及全部原始日志，retry2性能不采纳。进程退出GPU1再次无PID/100%，仅新context同步探针恢复成功。下一诊断先写异常/回归JSON和冲突张量，两rank广播验收状态一致退出，严格latent相等门不放宽。
- P1-only SP2 diagnostic 在同步验收通信下FP16/FP8的HHHH/HH四行、12次请求latent全精确相同，未复现先前首FP8处的隐藏异常；不能据此推断原错根因。随后SP2 FP8+stream HHHH/P1 warmup明确触发同精度全RGB校验失败，equal_float=false、max_uint8_abs_diff=17、243帧，异常先落盘成功。两个rank已退出、两卡恢复idle；监测在异常收尾另报查询错误，整批耗时仍拒绝。原始stream_numerical_conflict.json、exception_rank0/1.txt保留。下一最小VAE-only冻结latent探针逐项核对跨rank权重/输入/输出，再判断global tile归属变化，不放宽相等门。

## 完整三输入顺序与邻接对照

requests_sp2_fixed 保留 native tile owner 后，原 mode-major 顺序仍在首 FP8 HHHH/P1 的 latent 回归失败，video/audio maxabs 5.961133/0.796836。异常先落盘与两rank同步验收使原始异常可见；该批全部速度拒绝。此前 P1-only FP16/FP8 四行采样全等，因此不是已证明的 FP8 DiT 改动，跨任务/步数切换影响仍待定位。

新增 --case-local 仅改变测量顺序：对同一步数、同一输入先测 FP16→FP8→FP8_stream，再切下输入；每模式保持相同独立warmup及原正式请求数，精确latent/RGB/资源门不变。该方法缩短配对间隔，若通过只验收同case对照，不声称混合任务状态问题已修复。requests_sp2_case_local 为独立全18行批次，旧失败原始文件不覆盖。
