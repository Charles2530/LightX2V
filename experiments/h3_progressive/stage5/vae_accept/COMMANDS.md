# VAE 验收复现

使用仓库 `.venv_h3_runtime`，所有产物位于当前 AFS 工作包。E 与 F 的 GPU 正式请求错峰。`run_batch.py` 复用既有 gpu_watch 和 guard，记录两卡资源、工作区间、退出及清理；`{TASK}`、`{WORK}` 由该脚本替换为本批记录路径。

## 冻结 latent 解码

HHHH 和 HH 各 48 条，同条使用 FP16 / 核心 FP8 解码，以下两批串行。

```bash
.venv_h3_runtime/bin/python experiments/h3_progressive/stage5/run_batch.py --folder experiments/h3_progressive/stage5/vae_accept --label replay_HHHH --visible 0 --port 29820 -- .venv_h3_runtime/bin/python experiments/h3_progressive/stage5/vae_accept/replay.py --sources HHHH --launch-record '{TASK}' --workload-record '{WORK}'
.venv_h3_runtime/bin/python experiments/h3_progressive/stage5/run_batch.py --folder experiments/h3_progressive/stage5/vae_accept --label replay_HH --visible 0 --port 29821 -- .venv_h3_runtime/bin/python experiments/h3_progressive/stage5/vae_accept/replay.py --sources HH --launch-record '{TASK}' --workload-record '{WORK}'
```

CPU 画质可在成对解码落盘后按 shard 0/1/2/3 分成四个独立进程，各 4 线程。已有 quality.json 自动跳过；分片列表以当前已完成 pair.json 排序，新批解码完成后再运行四个 shard 即覆盖新样本。

```bash
/mnt/afs_1/charles/envs/vbench/bin/python experiments/h3_progressive/stage5/vae_accept/evaluate.py --shard 0 --shards 4 --threads 4
```

## 完整请求叠加

每个批次同进程比较 FP16、FP8、FP8+流式；P1 两种步数各 3 次，I01/F01 两种步数各 1 次。每路径/几何均先预热。原生 decoder 和单卡 HHHH 冻结 latent 的回归包含在运行中。

```bash
.venv_h3_runtime/bin/python experiments/h3_progressive/stage5/run_batch.py --folder experiments/h3_progressive/stage5/vae_accept --label requests_sp1 --visible 0 --port 29822 -- .venv_h3_runtime/bin/python experiments/h3_progressive/stage5/vae_accept/stacked_requests.py --sp 1 --output experiments/h3_progressive/stage5/vae_accept/requests_sp1 --launch-record '{TASK}' --workload-record '{WORK}'
.venv_h3_runtime/bin/python experiments/h3_progressive/stage5/run_batch.py --folder experiments/h3_progressive/stage5/vae_accept --label requests_sp2 --visible 0,1 --port 29823 -- .venv_h3_runtime/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 experiments/h3_progressive/stage5/vae_accept/stacked_requests.py --sp 2 --output experiments/h3_progressive/stage5/vae_accept/requests_sp2 --launch-record '{TASK}' --workload-record '{WORK}'
.venv_h3_runtime/bin/python experiments/h3_progressive/stage5/vae_accept/report.py
```

请求输出目录必须为新目录。失败保留原目录和资源记录，恢复时另指定输出与 label；资源失败的速度不纳入正式表。SP2 流式在 warmup 中核对同精度完整 float/uint8 RGB，有差异写 stream_numerical_conflict.json 后终止，不继续声称叠加成功。

CPU 指标以持久父进程等待所有 shard，避免临时 Popen 父进程退出后被工具会话一并收尾。完整运行可使用以下命令，已有 quality.json 自动跳过。

```bash
.venv_h3_runtime/bin/python experiments/h3_progressive/stage5/vae_accept/cpu_batch.py --label evaluate_final
```

`cpu_batch.py` 为调度器，实际模型评测固定调用既有 vbench Python；它保留各 shard 日志及退出码，不创建环境。

## SP2 异常定位

完整重跑 retry2 用 SIGUSR1 取得 rank0 异常收尾与 rank1 下一 barrier 的分离栈；下列 P1 子集只用于诊断，不冒充18行正式叠加。任务内 Pipeline 在原有 `__exit__` 前保存异常；回归 JSON 每次落盘，冲突保存 CPU 张量并向两 rank 广播失败，精确相等门不放宽。

```bash
.venv_h3_runtime/bin/python experiments/h3_progressive/stage5/run_batch.py --folder experiments/h3_progressive/stage5/vae_accept --label requests_sp2_diagnostic --visible 0,1 --port 29827 -- .venv_h3_runtime/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 experiments/h3_progressive/stage5/vae_accept/stacked_requests.py --sp 2 --ids T01_P1 --debug-stages --output experiments/h3_progressive/stage5/vae_accept/requests_sp2_diagnostic --launch-record '{TASK}' --workload-record '{WORK}'
```

冻结 P1 的 SP2 VAE-only 探针使用同一 LightVAE/FP8 配置，仅加载 VAE。首轮 `sp2_decode_probe` 保留旧逐clip分配的反例；修复后用新目录/label再跑，核对同rank重复、跨rank差及修后native/stream全RGB等值。

```bash
.venv_h3_runtime/bin/python experiments/h3_progressive/stage5/run_batch.py --folder experiments/h3_progressive/stage5/vae_accept --label sp2_decode_probe_fixed --visible 0,1 --port 29829 -- .venv_h3_runtime/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 experiments/h3_progressive/stage5/vae_accept/sp2_decode_probe.py --output experiments/h3_progressive/stage5/vae_accept/sp2_decode_probe_fixed --launch-record '{TASK}' --workload-record '{WORK}'
```

修后完整SP2正式批次单独指定 `requests_sp2_fixed` 为系统验收来源；等待资源窗口，18行同进程全部重测，不沿用失败批速度。

```bash
.venv_h3_runtime/bin/python experiments/h3_progressive/stage5/run_batch.py --folder experiments/h3_progressive/stage5/vae_accept --label requests_sp2_fixed --visible 0,1 --port 29830 -- .venv_h3_runtime/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 experiments/h3_progressive/stage5/vae_accept/stacked_requests.py --sp 2 --debug-stages --output experiments/h3_progressive/stage5/vae_accept/requests_sp2_fixed --launch-record '{TASK}' --workload-record '{WORK}'
```

## 同case邻接正式对照

完整mode-major顺序在FP8首P1的采样latent回归失败，旧批性能全部拒绝。最终`requests_sp2_case_local`使用同case邻接FP16/FP8/FP8stream，每路径独立warmup，仍18配置行/30次正式请求；这不宣称跨任务状态问题已修复。

```bash
.venv_h3_runtime/bin/python experiments/h3_progressive/stage5/run_batch.py --folder experiments/h3_progressive/stage5/vae_accept --label requests_sp2_case_local --visible 0,1 --port 29831 -- .venv_h3_runtime/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 experiments/h3_progressive/stage5/vae_accept/stacked_requests.py --sp 2 --case-local --debug-stages --output experiments/h3_progressive/stage5/vae_accept/requests_sp2_case_local --launch-record '{TASK}' --workload-record '{WORK}'
```
