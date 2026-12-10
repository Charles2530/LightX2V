# 失败与修正记录

- 解码启动时外部脚本命名为statistics.py，遮蔽Python标准库statistics，torch.compile导入到它并报GPU环境缺sklearn。根因是模块同名，不是模型依赖缺失。将实验脚本改名risk_statistics.py，不安装额外GPU依赖；已有统计产物不变。

- 指定的S(k)使用下一次草稿；k3时S3=L3完全相同。保留指定结果作为恒等自检，另报仅用当前与前一次草稿的S_causal。指定S选集和重放均属于analysis-only，不据此宣称可在线部署。
- 同帧邻居、相邻帧及参考帧直接替代多增加误差，未得到可用的免训练提交值。
- oracle均值在文字k2部分区域降低latent和像素误差，但MUSIQ并不一致改善；误差降低不等同于局部感知画质提高。
- 同预算R-only未在三场景两档的局部MUSIQ或Laplacian超过seed间1σ。文字50%全图MUSIQ+1.08σ、人脸30% V-only局部MUSIQ+1.07σ保留为例外，不外推为稳定收益。
- 阶段5按停止条件未执行，无真实推理速度、训练参数量或训练耗时数据。
