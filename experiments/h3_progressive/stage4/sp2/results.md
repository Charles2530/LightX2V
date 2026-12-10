# SP2逐头通信合并试验

P1 seed0，n=1prompt×1seed，每配置预热后3次正式请求，2×RTX5090。真实整请求，wall取两rank最大完成耗时再取中位；资源前后边界检查，不声称连续独占。原每头pack/scale/attention保持不变，只将各头相同目的rank的payload/scale分段聚合，通信后按原形状还原；没有改量化粒度。

| 配置 | 请求中位 / 秒 | step均值中位 / ms | rank0峰值 / GiB | rank1峰值 / GiB | 边界通过 |
|---|---:|---:|---:|---:|---|
| HHHH_legacy | 21.441 | 4238.160 | 14.221 | 12.002 | 3/3 |
| HHHH_merged | 24.953 | 5119.193 | 14.221 | 12.002 | 3/3 |
| HH_legacy | 12.963 | 4265.839 | 14.058 | 11.839 | 3/3 |
| HH_merged | 14.619 | 5122.402 | 14.058 | 11.839 | 3/3 |

## 数值与负面结果

- HHHH_merged：`{'video': {'equal': True, 'max_abs_diff': 0.0, 'cosine': 0.9999999999994817}, 'audio': {'equal': True, 'max_abs_diff': 0.0, 'cosine': 0.999999999999997}}`。
- HH_merged：`{'video': {'equal': True, 'max_abs_diff': 0.0, 'cosine': 0.9999999999995186}, 'audio': {'equal': True, 'max_abs_diff': 0.0, 'cosine': 1.000000000000003}}`。

合并通信保持P1最终latent逐元素相等，但请求更慢：HHHH约21.441→24.953秒、HH约12.963→14.619秒。聚合需要额外stack/copy并损失逐头计算/通信重叠；这是源码机制解释，未以独立时间线证明每项占比。不合入默认，也不宣称系统加速。

每block通信逻辑调用由112次payload/scale all-to-all+1aux gather缩为4次all-to-all+1aux gather；每步50层加最终gather，预期5651→251。该数来自实际wrapper结构的调用计数推导，不冒充本轮profiler实测；逻辑字节不因聚合省掉FP8payload/scale，只增加本地临时缓冲。

## 编译边界

聚合包装显式torch.compiler.disable，以避免逐头Python head_index guard；原legacy日志是否触发recompile需原样记录，不能称全部eager消失。此路径为了保持等价仍保留逐头attention，且wrapper本身为eager，不满足“全图编译”的声明。Dynamo全局计数见report.json，不能伪造成每个函数独立编译计数。

## 五prompt单卡对照

n=5prompt×seed0，SP2 HH新路径一次正式请求/输入，单卡参考来自冻结stage3；不是同状态逐层消融，不声明单卡质量结论直接覆盖。

| 场景 | video余弦 | audio余弦 | 逐元素相等 |
|---|---:|---:|---|
| T01_P1 | 0.929748 | 0.985946 | False |
| T02_P2 | 0.857194 | 0.959553 | False |
| T03_FACE | 0.986144 | 0.980442 | False |
| T04_TEXT | 0.975170 | 0.993740 | False |
| T05_FUR | 0.923658 | 0.995384 | False |

默认路径未修改，试验代码位于task工作包sp2/aggregate.py。批次退出和错误日志保留；若无稳定速度收益不进行生产配置改动。
