# 流式解码复现

在仓库根目录使用现有`.venv_h3_runtime`。`stream_study.py`以冻结stage3/full/HH真实latent为输入，默认七条、seed0、FP16 decoder。输出目录须不存在，原始结果不覆盖。它还支持单独的`--precision fp8`，本次未执行，不能声称已验证叠加收益。

```bash
CUDA_VISIBLE_DEVICES=0 MASTER_PORT=29781 .venv_h3_runtime/bin/python tools/h3_5090/run_progressive_guarded.py --record experiments/h3_progressive/stage4/vae/stream_followup/task_fp16.json --devices GPU-a744b96f-a2a0-8a25-ca2d-4ee6774bc117 GPU-9abc7d75-45fc-3dd8-5580-38d6688eacf8 -- .venv_h3_runtime/bin/python experiments/h3_progressive/stage4/vae/stream_study.py --precision fp16
CUDA_VISIBLE_DEVICES=0 MASTER_PORT=29782 .venv_h3_runtime/bin/python tools/h3_5090/run_progressive_guarded.py --record experiments/h3_progressive/stage4/vae/stream_followup/task_requests.json --devices GPU-a744b96f-a2a0-8a25-ca2d-4ee6774bc117 GPU-9abc7d75-45fc-3dd8-5580-38d6688eacf8 -- .venv_h3_runtime/bin/python experiments/h3_progressive/stage4/vae/request_study.py --sp 1 --candidate stream
.venv_h3_runtime/bin/python experiments/h3_progressive/stage4/vae/report_stream.py
```

每批先运行`tools/runtime/gpu_watch.py capture`，取得空闲采样再启动，任务结束取得后侧采样后发送SIGTERM给本人capture，确认退出，再以对应task记录运行check；实际原命令/任务PID、启动tick、时钟与退出码在task_*.json，样本在watch_*，报告在resource_check_*.json。launcher时限3500秒，并在超时时清理其自身子进程组。资源检查范围是离散采样的GPU竞争，CPU和存储仍可能波动。

前两批完整请求的guard全生命周期监测均在解释器收尾出现超时，耗时不采纳。第三批命令显式保存工作区间，保持原阈值，另核进程退出及GPU清理。

```bash
CUDA_VISIBLE_DEVICES=0 MASTER_PORT=29784 .venv_h3_runtime/bin/python tools/h3_5090/run_progressive_guarded.py --record experiments/h3_progressive/stage4/vae/stream_followup/task_requests_scoped.json --devices GPU-a744b96f-a2a0-8a25-ca2d-4ee6774bc117 GPU-9abc7d75-45fc-3dd8-5580-38d6688eacf8 -- .venv_h3_runtime/bin/python experiments/h3_progressive/stage4/vae/request_study.py --sp 1 --candidate stream --output experiments/h3_progressive/stage4/vae/stream_requests_sp1_scoped --launch-record experiments/h3_progressive/stage4/vae/stream_followup/task_requests_scoped.json --workload-record experiments/h3_progressive/stage4/vae/stream_followup/workload_requests_scoped.json
.venv_h3_runtime/bin/python tools/runtime/gpu_watch.py check --samples experiments/h3_progressive/stage4/vae/stream_followup/watch_requests_scoped/samples.jsonl --task experiments/h3_progressive/stage4/vae/stream_followup/workload_requests_scoped.json
```
