# 原有单卡/SP2 latent偏差

仅CPU读取已有P1 seed0，n=1，不启动任何新GPU任务；未做新的SP2通信优化。数据来源见JSON，资源状态沿各原任务记录。

| A | B | 模态 | 余弦 | 最大差 |
|---|---|---|---:|---:|
| SP2_LLHH050_rank0 | single_LLHH050 | video | 0.900079 | 4.837590 |
| SP2_LLHH050_rank0 | single_LLHH050 | audio | 0.980597 | 0.487335 |
| SP2_LLHH050 | single_LLHH050 | video | 0.889559 | 4.553954 |
| SP2_LLHH050 | single_LLHH050 | audio | 0.983204 | 0.476139 |
| SP2_LLHH050_rank0 | SP2_LLHH050 | video | 0.909015 | 4.580374 |
| SP2_LLHH050_rank0 | SP2_LLHH050 | audio | 0.986539 | 0.408358 |
| SP2_HHHH | single_HHHH | video | 0.883536 | 5.870089 |
| SP2_HHHH | single_HHHH | audio | 0.987835 | 0.746967 |

数值更接近单卡可支持“部分差异来自SP路径”的解释，但没有同状态逐层消融，不能唯一归因于FP8交换，更不能据一个seed让单卡全量画质结论直接覆盖SP2。SP2通信合并与去重编译不属于本轮单卡主线，尚未执行。
