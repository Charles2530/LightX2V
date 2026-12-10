# 运行与方法限制

- 预测器分析第一次启动过早，读取了setup_analysis正在重写的新目录NPZ，出现Truncated file header。源数据未写入。等待准备进程完成后再运行分析，所有后续步骤顺序启动。
- S读取未来草稿，S3=L3；仅用于明确标记的oracle选集/重放，不是在线输入。
- 保存数据没有各步完整hidden state或原生稀疏block map。稀疏map权重暂跳过；如训练门槛满足，再独立捕获可见hidden特征。

- 六个轻量头都在第1epoch达到最低跨视频验证损失；后续6epoch不改善。按预设early stopping保留第1epoch权重，没有在测试视频上调参。
- 空间均值、参考局部匹配、时间拷贝、邻居变化残差均未在三个重点局部的“大差低V”集合优于Direct。部分随机/打乱残差损伤反而更小。
- 小头未稳定复现oracle收益，打乱上下文没有持续削弱收益。判读为受限的情况C；不进入在线三动作采样，也不生成在线速度、Sync-C/Sync-D或主体一致性数值。
- 没有完整原生sparse block map、source coverage/value novelty，v3未执行；当前hidden为固定64维投影。未用不等价统计替代缺失特征。
- 原始训练日志中的requires_grad标量转换为PyTorch警告，不是失败；标量仅记日志，当前脚本已改为detach后转换，训练权重与损失定义不变。
- 首次最终验收在音视频解码成功后，记录文件大小时误把stat.st_size当函数调用，报TypeError。仅修正验收脚本属性读取，再完整重跑；不改实验结果或视频。
