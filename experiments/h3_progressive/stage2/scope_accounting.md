# 实际 SP 序列与通信口径

P1 的原始 packed rows 为 text-prefix 537 + audio 810 + target-video 72,576 = 73,923；0.5低网格为 537 + 810 + 18,144 = 19,491。

原生 SP2 打包每步重新按实际长度求分片，使用1行 replicated aux prefix 处理奇数长度；高阶段 main shard=36,961 行，低阶段 main shard=9,745 行，均无新增零 padding。一个aux行的复制不等于全部前缀都复制。

clean trace 每rank每step的逐次显式通信事实为：5,600次 `all_to_allv`、50次 `allgather_into_tensor_coalesced`、1次 `all_gather`。low逻辑输入总计718,927,104字节，high为2,230,830,336字节。逻辑输入计数包含collective API输入，不是线缆实际传输计数，也不能直接代表跨卡净payload。

通信事件均有唯一 `record_param_comms` 关联（本次 binding gap=0），具体组、dtype和每次字节在analysis_complete/breakdown_facts.json。计算/通信覆盖可重叠，不跨rank相加。profiler会改变发射/同步开销，不用这些诊断跨度取代正式请求测量。

当前实测二卡走PCIe，低网格的权重搬运并未按token数减少。基线全图/小图顺序成本测量、两卡H2D微测和生产trace三者分别存档，不把理论下限混成实测H2D。
