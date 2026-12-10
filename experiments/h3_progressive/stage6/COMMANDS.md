# 运行入口

从仓库根目录执行，使用既有 .venv_h3_runtime，所有GPU批串行，CPU重评测避开正式测速。

## A：SP2窗口4

```bash
.venv_h3_runtime/bin/python experiments/h3_progressive/stage5/run_batch.py --folder experiments/h3_progressive/stage6 --label A_sp2_w4 --visible 0,1 --port 29841 -- .venv_h3_runtime/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 experiments/h3_progressive/stage6/run.py --sp 2 --window 4 --output experiments/h3_progressive/stage6/A_sp2_w4 --launch-record '{TASK}' --workload-record '{WORK}'
```

## B：单卡计时与筛选

八个变体定义见variants.json。HHHH/HHH/HH质量沿用旧48全集，P1同栈时间重测。B_screen以P1 warmup+3开始，其他六prompt各seed0生成一次，--warmup-p1-only用于只暖P1；其他形状首编译仅计入原始生成时间，表2统一使用P1三次中位。

```bash
.venv_h3_runtime/bin/python experiments/h3_progressive/stage6/evaluate.py --source experiments/h3_progressive/stage6/B_screen --output experiments/h3_progressive/stage6/B_eval --workers 4
.venv_h3_runtime/bin/python experiments/h3_progressive/stage6/analyze.py
.venv_h3_runtime/bin/python experiments/h3_progressive/stage6/media_check.py --source experiments/h3_progressive/stage6
```

CPU evaluator固定使用/mnt/afs_1/charles/envs/vbench/bin/python，复用原metrics/flow_warp/anti，无指标替换。完整执行命令、设备UUID、开始结束与返回码见task_*.json、workload_*.json；持续资源检查和清理见resources_*.json、cleanup_*.json。profile独立运行，通信与DiT内部重叠，不加总为请求。

八候选最终筛选命令（A结束且两卡空闲后执行）。P1含预热+3，其余质量样本一次；4步原始数组索引与bump见variants.json。

```bash
.venv_h3_runtime/bin/python experiments/h3_progressive/stage5/run_batch.py --folder experiments/h3_progressive/stage6 --label B_screen --visible 0 --port 29842 -- .venv_h3_runtime/bin/python experiments/h3_progressive/stage6/run.py --sp 1 --output experiments/h3_progressive/stage6/B_screen --variants HLLH050_B000 HLLH050_B005 HLLH050_B010 HMLH_B000 HMMH075_B000 HLH050_B000 HLH050_B005 HLH050_B010 --ids T01_P1 T03_FACE T04_TEXT I01_P5 I02_FACE F01_CLAP F05_STATIC_FACE --warmup-p1-only --launch-record '{TASK}' --workload-record '{WORK}'
```
