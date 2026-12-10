# 本轮实际GPU命令与退出状态

命令从项目根目录运行；单卡均CUDA_VISIBLE_DEVICES=0，独立MASTER_PORT避免重复初始化冲突。每批3500秒guard，正式请求前后边界检查，不声称连续独占。已停止、异常和无效消融不删除，也不纳入质量结论。

## task_ablation_LLHH050_BLUR.json

```bash
CUDA_VISIBLE_DEVICES=0 /mnt/afs_1/charles/codes/5090/LightX2V-main/.venv_h3_runtime/bin/python /mnt/afs_1/charles/codes/5090/LightX2V-main/experiments/h3_progressive/stage3/run_experiment.py --output /mnt/afs_1/charles/codes/5090/LightX2V-main/experiments/h3_progressive/stage3/ablations --definitions /mnt/afs_1/charles/codes/5090/LightX2V-main/experiments/h3_progressive/stage3/ablations.json --variants LLHH050_BLUR --ids T01_P1 T03_FACE T04_TEXT I01_P5 I02_FACE F01_CLAP F05_STATIC_FACE --seeds 0
```

退出码：0。

## task_ablation_LLHH050_BUMP005.json

```bash
CUDA_VISIBLE_DEVICES=0 /mnt/afs_1/charles/codes/5090/LightX2V-main/.venv_h3_runtime/bin/python /mnt/afs_1/charles/codes/5090/LightX2V-main/experiments/h3_progressive/stage3/run_experiment.py --output /mnt/afs_1/charles/codes/5090/LightX2V-main/experiments/h3_progressive/stage3/ablations --definitions /mnt/afs_1/charles/codes/5090/LightX2V-main/experiments/h3_progressive/stage3/ablations.json --variants LLHH050_BUMP005 --ids T01_P1 T03_FACE T04_TEXT I01_P5 I02_FACE F01_CLAP F05_STATIC_FACE --seeds 0
```

退出码：0。

## task_ablation_LLHH050_BUMP010.json

```bash
CUDA_VISIBLE_DEVICES=0 /mnt/afs_1/charles/codes/5090/LightX2V-main/.venv_h3_runtime/bin/python /mnt/afs_1/charles/codes/5090/LightX2V-main/experiments/h3_progressive/stage3/run_experiment.py --output /mnt/afs_1/charles/codes/5090/LightX2V-main/experiments/h3_progressive/stage3/ablations --definitions /mnt/afs_1/charles/codes/5090/LightX2V-main/experiments/h3_progressive/stage3/ablations.json --variants LLHH050_BUMP010 --ids T01_P1 T03_FACE T04_TEXT I01_P5 I02_FACE F01_CLAP F05_STATIC_FACE --seeds 0
```

退出码：0。

## task_ablation_LLHH050_FULLCOND.json

```bash
CUDA_VISIBLE_DEVICES=0 /mnt/afs_1/charles/codes/5090/LightX2V-main/.venv_h3_runtime/bin/python /mnt/afs_1/charles/codes/5090/LightX2V-main/experiments/h3_progressive/stage3/run_experiment.py --output /mnt/afs_1/charles/codes/5090/LightX2V-main/experiments/h3_progressive/stage3/ablations --definitions /mnt/afs_1/charles/codes/5090/LightX2V-main/experiments/h3_progressive/stage3/ablations.json --variants LLHH050_FULLCOND --ids T01_P1 T03_FACE T04_TEXT I01_P5 I02_FACE F01_CLAP F05_STATIC_FACE --seeds 0
```

退出码：0。

## task_audio_replay.json

```bash
CUDA_VISIBLE_DEVICES=0 .venv_h3_runtime/bin/python experiments/h3_progressive/stage3/run_experiment.py --output experiments/h3_progressive/stage3/audio_replay --definitions experiments/h3_progressive/stage3/ablations.json --variants LLHH050_REPLAY --ids T01_P1 T03_FACE T04_TEXT I01_P5 I02_FACE F01_CLAP F05_STATIC_FACE --seeds 0
```

退出码：0。

## task_full_HH.json

```bash
CUDA_VISIBLE_DEVICES=0 /mnt/afs_1/charles/codes/5090/LightX2V-main/.venv_h3_runtime/bin/python /mnt/afs_1/charles/codes/5090/LightX2V-main/experiments/h3_progressive/stage3/run_experiment.py --output /mnt/afs_1/charles/codes/5090/LightX2V-main/experiments/h3_progressive/stage3/full --definitions /mnt/afs_1/charles/codes/5090/LightX2V-main/experiments/h3_progressive/stage3/full_variants.json --variants HH --seeds 0 1 2
```

退出码：0。

## task_full_HHH.json

```bash
CUDA_VISIBLE_DEVICES=0 /mnt/afs_1/charles/codes/5090/LightX2V-main/.venv_h3_runtime/bin/python /mnt/afs_1/charles/codes/5090/LightX2V-main/experiments/h3_progressive/stage3/run_experiment.py --output /mnt/afs_1/charles/codes/5090/LightX2V-main/experiments/h3_progressive/stage3/full --definitions /mnt/afs_1/charles/codes/5090/LightX2V-main/experiments/h3_progressive/stage3/full_variants.json --variants HHH --seeds 0 1 2
```

退出码：0。

## task_full_LLHH050.json

```bash
CUDA_VISIBLE_DEVICES=0 /mnt/afs_1/charles/codes/5090/LightX2V-main/.venv_h3_runtime/bin/python /mnt/afs_1/charles/codes/5090/LightX2V-main/experiments/h3_progressive/stage3/run_experiment.py --output /mnt/afs_1/charles/codes/5090/LightX2V-main/experiments/h3_progressive/stage3/full --definitions /mnt/afs_1/charles/codes/5090/LightX2V-main/experiments/h3_progressive/stage3/full_variants.json --variants LLHH050 --seeds 0 1 2
```

退出码：0。

## task_full_LLHH050_BUMP010.json

```bash
CUDA_VISIBLE_DEVICES=0 /mnt/afs_1/charles/codes/5090/LightX2V-main/.venv_h3_runtime/bin/python /mnt/afs_1/charles/codes/5090/LightX2V-main/experiments/h3_progressive/stage3/run_experiment.py --output /mnt/afs_1/charles/codes/5090/LightX2V-main/experiments/h3_progressive/stage3/full --definitions /mnt/afs_1/charles/codes/5090/LightX2V-main/experiments/h3_progressive/stage3/full_variants.json --variants LLHH050_BUMP010 --seeds 0 1 2
```

退出码：0。

## task_full_LLLH050.json

```bash
CUDA_VISIBLE_DEVICES=0 /mnt/afs_1/charles/codes/5090/LightX2V-main/.venv_h3_runtime/bin/python /mnt/afs_1/charles/codes/5090/LightX2V-main/experiments/h3_progressive/stage3/run_experiment.py --output /mnt/afs_1/charles/codes/5090/LightX2V-main/experiments/h3_progressive/stage3/full --definitions /mnt/afs_1/charles/codes/5090/LightX2V-main/experiments/h3_progressive/stage3/full_variants.json --variants LLLH050 --seeds 0 1 2
```

退出码：0。

## task_fullcond_fixed.json

```bash
CUDA_VISIBLE_DEVICES=0 .venv_h3_runtime/bin/python experiments/h3_progressive/stage3/run_experiment.py --output experiments/h3_progressive/stage3/ablations --definitions experiments/h3_progressive/stage3/ablations.json --variants LLHH050_FULLCOND --ids T01_P1 T03_FACE T04_TEXT I01_P5 I02_FACE F01_CLAP F05_STATIC_FACE --seeds 0
```

退出码：-15。

## task_fullcond_fixed_retry.json

```bash
CUDA_VISIBLE_DEVICES=0 .venv_h3_runtime/bin/python experiments/h3_progressive/stage3/run_experiment.py --output experiments/h3_progressive/stage3/ablations --definitions experiments/h3_progressive/stage3/ablations.json --variants LLHH050_FULLCOND --ids T01_P1 T03_FACE T04_TEXT I01_P5 I02_FACE F01_CLAP F05_STATIC_FACE --seeds 0
```

退出码：0。

## task_fullcond_matched.json

```bash
CUDA_VISIBLE_DEVICES=0 /mnt/afs_1/charles/codes/5090/LightX2V-main/.venv_h3_runtime/bin/python /mnt/afs_1/charles/codes/5090/LightX2V-main/experiments/h3_progressive/stage3/run_experiment.py --output /mnt/afs_1/charles/codes/5090/LightX2V-main/experiments/h3_progressive/stage3/fullcond_matched --definitions /mnt/afs_1/charles/codes/5090/LightX2V-main/experiments/h3_progressive/stage3/ablations.json --variants LLHH050 LLHH050_FULLCOND --ids T01_P1 --seeds 0
```

退出码：0。

## task_screen.json

```bash
CUDA_VISIBLE_DEVICES=0 .venv_h3_runtime/bin/python experiments/h3_progressive/stage3/run_experiment.py --output experiments/h3_progressive/stage3/screen --variants LLHH050 LLHH050FRESH LLLH050 L0375L050HH LLHH0375 HHH HH --ids T01_P1 T03_FACE T04_TEXT I01_P5 I02_FACE F01_CLAP F05_STATIC_FACE --seeds 0
```

退出码：0。
