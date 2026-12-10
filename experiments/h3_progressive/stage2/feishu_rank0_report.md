#### 低阶段 rank0 计算与广播

n=1 prompt × 1 seed（P1 seed0），2×RTX 5090，同模型进程，每配置完整预热后3次正式请求；表中为两rank完成耗时最大值的中位数。资源前后边界检查12/12通过，只有边界观察，不声称连续独占。无 profiler，使用请求内部 CUDA event 与相同 latent 捕获。

| 配置 | 请求中位 / s | step0 / ms | step1 / ms | step2 / ms | step3 / ms | rank0峰值 / GiB | rank1峰值 / GiB |
|---|---:|---:|---:|---:|---:|---:|---:|
| HHHH | 21.391 | 4253.357 | 4222.678 | 4215.044 | 4225.497 | 14.222 | 12.002 |
| HHHH_rank0flag | 21.491 | 4276.930 | 4237.496 | 4251.027 | 4247.555 | 14.222 | 12.002 |
| LLHH050 | 17.645 | 2315.424 | 2281.811 | 4263.159 | 4234.292 | 14.247 | 12.028 |
| LLHH050_rank0 | 16.485 | 1755.061 | 1757.245 | 4276.251 | 4236.148 | 14.247 | 12.028 |

原LLHH050→rank0方案请求减少 6.58%，属于额外的SP调度收益，不与少算token本身的收益混淆。低网格一步仍约1.8秒，未达到提示词中1.6秒的条件，因此本轮未追加LLLH050画质测试。

- 数值和范围

- HHHH代码修改前后的视频/音频latent逐元素相等，最大差值均为0；HHHH开启flag但不启用渐进时也完全相等。证据 `hhhh_before_after_code.json` 及 `HHHH_rank0flag/metrics.json`。
- 低阶段各rank独立完整计算的首个候选在跨rank最终latent检查失败，已拒绝。新候选只让SP组首rank计算低网格，广播video/audio预测，各rank执行相同scheduler更新；高阶段恢复原生Ulysses。
- 新候选每配置首个正式请求都核对两rank最终latent完全相同。这是分布式状态一致性检查，不是与原LLHH050的质量等价。

| 相对原LLHH050 | 最大绝对差 | 余弦相似度 | 逐元素相等 |
|---|---:|---:|---|
| video | 4.580374 | 0.909015 | False |
| audio | 0.408358 | 0.986539 | False |

取消低阶段FP8序列交换改变了数值路径，不能将非零差异视为已获准质量损失。仅默认关闭的研究开关 `cr_lowres_rank0_sp`，需要 `tensor_parallel=false`；没有修改HHHH默认或推荐其替代生产配置。尚未在16×3上测此候选，也未收集人工GSB、CLAP或DeSync。

- 覆盖与未做项

- 已完成：单/双卡低高步clean+shape诊断、每步通信次数与逻辑字节、Dynamo guard复现、rank0低步候选的同进程正式对照、HHHH一致性、显存与数值。
- 不先扩大block预取/常驻：低步约0.344秒H2D中约0.303秒与kernel重叠，当前证据不支持其主导。CPU同步等待不能直接删除。
- 未测：低阶段dense Sage2/较低SLA稀疏率、动态维/提高compile缓存上限消融、CUDA Graph、常驻块新配置、8卡或TP。FA2/FA3/FA4不可调用，不提供伪造的速度行。
- 日志仍记录逐头 `unpack_qkv` 达recompile_limit=8并回退eager。新方案不声称全图编译；所报正式结果反映实际执行路径。

完整配置、命令、task退出和每次测量保留在 `stage2/lowres_rank0/`、`task_lowres_rank0.json`。本结果只支持该Prompt的性能候选，阶段3必须继续使用冻结评测集和CI/GSB门槛。

| 原声视频 | 原LLHH050 SP2 | 低阶段rank0计算 |
|---|---|---|
| P1 seed0 | ![原LLHH050](lowres_rank0/LLHH050/measured_0.mp4) | ![低阶段rank0](lowres_rank0/LLHH050_rank0/measured_0.mp4) |
