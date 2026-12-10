#### 修复 LoRA 的训练前置核查

- 已在项目内独立准备可训练 Diffusers 与 PEFT，推理环境不替换。真实 H3 架构的 meta 实例与官方 Turbo-SLA LoRA 的全部 312 个投影形状匹配，rank=128、alpha=128。
- 这只验证架构与权重键合同，不是数值对齐，也没有执行训练。当前训练步数为 0，无 Turbo-PR checkpoint。
- 原始 H3 共 33,122,992,896 参数，BF16 权重下限约 61.70 GiB；原 rank-128 LoRA 有 691,798,016 个参数，LoRA 权重、梯度和 FP32 Adam 状态合计约 7.73 GiB。两张 5090 总显存约 63.69 GiB，尚未计激活和 FSDP all-gather 就不足。
  - 因此不能直接沿用手册中八卡的全显存训练配置。需要先接入并验证 CPU offload 或量化可训练底座，再做同一真实输入的训练／推理前向数值对齐。
  - 现有 `lightx2v_train` 已提供 H3 的可训练模型和 FSDP2 接线；当前 Sage2 推理 kernel 不等同于具备相同数值的可反传 SLA 后端。
- 免训练 LLHH 的画质指标已出现损失，不能跳过这些前置步骤，仅靠生成一个 LoRA 文件就声称修复成功。训练集需与 P1/P2/P5 评测 prompt 分离，后续还需检查 HHHH 回归、音频及同步。
- 实际核查脚本与结果在 `experiments/h3_progressive/training_preflight.py`、`training_preflight.json`。可训练源码固定为 Diffusers `f112184d8b88`，依赖位于 `runtime/h3_train/`。
