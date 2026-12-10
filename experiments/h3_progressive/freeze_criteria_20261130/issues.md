# 运行记录

- 首次试跑校准策略收紧为“第2、3次前向相同p，按原生1024行分桶后二次累计达到共同预算”，仅停止本轮自有runner，保留dense结果。正式冻结输出全部采用同一最终预算校准。
- 无OOM或推理异常；全部24个冻结配置完成。
- SyncNet使用官方公开参考代码和syncnet_v2/S3FD权重，放本产物目录。CPU评测依赖python_speech_features放持久化vbench环境；工具依赖最终单独放本目录.venv_tools。原vbench packaging/typing_extensions固定版本已恢复。
- 全仓pre-commit通过，无自动修正或源码变化；实验脚本另做Ruff检查。
