# 本轮实际执行命令

以下路径从项目根目录解析。单卡各批次串行，双卡任务独占两卡；请求前后边界协议，非连续独占声明。每个task根有PID/启动身份和小于一小时的期限。

## stage1/task_suite.json

```bash
CUDA_VISIBLE_DEVICES=0 MASTER_PORT=29720 .venv_h3_runtime/bin/python experiments/h3_progressive/eval/run_stage1.py --mode suite --output experiments/h3_progressive/stage1/baseline
```

退出码 0。

## stage1/task_hardware.json

```bash
CUDA_VISIBLE_DEVICES=0,1 .venv_h3_runtime/bin/python experiments/h3_progressive/eval/hardware_transfer.py
```

退出码 0。

## stage1/task_floor.json

```bash
CUDA_VISIBLE_DEVICES=0 MASTER_PORT=29722 .venv_h3_runtime/bin/python experiments/h3_progressive/eval/run_stage1.py --mode floor --output experiments/h3_progressive/stage1/floor
```

退出码 0。

## stage2/task_sp1_clean.json

```bash
CUDA_VISIBLE_DEVICES=0 MASTER_PORT=29724 .venv_h3_runtime/bin/python experiments/h3_progressive/eval/profile_stage2.py --sp 1 --output experiments/h3_progressive/stage2/sp1_clean
```

退出码 0。

## stage2/task_sp1_selected.json

```bash
CUDA_VISIBLE_DEVICES=0 MASTER_PORT=29726 .venv_h3_runtime/bin/python experiments/h3_progressive/eval/profile_selected_step.py --sp 1 --both --output experiments/h3_progressive/stage2/sp1_selected
```

退出码 0。

## stage2/task_sp2_scoped.json

```bash
CUDA_VISIBLE_DEVICES=0,1 .venv_h3_runtime/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 experiments/h3_progressive/eval/profile_selected_step.py --sp 2 --both --output experiments/h3_progressive/stage2/sp2_scoped
```

退出码 0。

## stage2/task_lowres_rank0.json

```bash
CUDA_VISIBLE_DEVICES=0,1 .venv_h3_runtime/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 experiments/h3_progressive/eval/compare_lowres_sp.py --output experiments/h3_progressive/stage2/lowres_rank0
```

退出码 0。
