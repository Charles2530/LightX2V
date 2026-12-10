# 新实验异常与处理

- 外部窗口脚本针对旧 Ulysses 接口，当前主线新增 valid_seq_len。启动前核对源码后，以任务内 window.py 接入该参数，调用当前 _run_attention，保留有效序列裁切；不修改外部脚本与生产源码。
- HLH CPU 测试首次收集失败 ModuleNotFoundError: lightx2v.models.schedulers.minimax_h3.packing。修正测试文件 import 为现有 networks/minimax_h3/packing，10 项全部通过。
- A_sp2_w4 预热：torch._dynamo hit config.recompile_limit (8)，函数 unpack_qkv，原因 head_index==7。首步编译约128秒，后续正常推进，预热不计入正式请求。正式批保持当前实际执行路径，若需上限补测另用新目录，不覆写本批。
- SP4：当前宿主仅暴露2张RTX5090，4/2/8三个窗口均未运行，非OOM。
- 本地分析脚本的一次sed批替换误匹配每行字符，语法检查立即发现。已重写同一task-local analyze.py，重新ruff/运行通过；GPU推理脚本及产物不受影响。
- A_profile_sp2在模型加载前退出：SyntaxError: source code cannot contain null bytes。续跑脚本torchrun后重复插入Python二进制，已改为torchrun直接接run.py；未产生GPU模型推理，使用新label A_profile_sp2_retry重跑。
- 通信离线全报告在通用_gap_diagnostics中对全请求百万事件耗时较长，数分钟未出首配置；仅停止本人解析器，原trace完整。改用既有parallel_report.collective_facts+trace_report显式correlation/External id关联，提取全请求Ulysses all-to-all GPU区间并集，不做无关全模型gap分析。首四步rank0已提取22400次all-to-all；profiling原始输入和trace不变。

- 通信覆盖：四步无未归属活动；三步rank0/rank1各有44.254/48.142毫秒SendRecv、两步各44.247/166.214毫秒SendRecv无法唯一关联record_param_comms。预期all-to-all计数22400/16800/11200均齐，报告仅统计明确归属的all-to-all，不将未知活动猜为Ulysses。
