# 实际执行命令

相对路径按项目根目录解析；MASTER_PORT 可为独立单卡进程分别指定，双卡用 torch.distributed.run。

## P1

```bash
CUDA_VISIBLE_DEVICES=0 .venv_h3_runtime/bin/python tools/h3_5090/run_progressive.py --source-config /mnt/afs_1/charles/experiments/minimax_h3/official_prompts_20261101/configs/P1/H3-20.json --prompt-file /mnt/afs_1/charles/experiments/minimax_h3/official_prompts_20261101/prompts/01_starship_t2va.txt --output experiments/h3_progressive/P1 --variants HHHH LHHH075 LLHH075 LLHH050 HHH --repeats 3
```

## P1_confirm

```bash
CUDA_VISIBLE_DEVICES=0 .venv_h3_runtime/bin/python tools/h3_5090/run_progressive.py --source-config /mnt/afs_1/charles/experiments/minimax_h3/official_prompts_20261101/configs/P1/H3-20.json --prompt-file /mnt/afs_1/charles/experiments/minimax_h3/official_prompts_20261101/prompts/01_starship_t2va.txt --output experiments/h3_progressive/P1_confirm --variants HHHH LLHH050 LLHH075 --repeats 3
```

## P2

```bash
CUDA_VISIBLE_DEVICES=1 .venv_h3_runtime/bin/python tools/h3_5090/run_progressive.py --source-config /mnt/afs_1/charles/experiments/minimax_h3/official_prompts_20261101/configs/P2/H3-20.json --prompt-file /mnt/afs_1/charles/experiments/minimax_h3/official_prompts_20261101/prompts/02_bakery_t2va.txt --output experiments/h3_progressive/P2 --variants HHHH LHHH075 LLHH075 LLHH050 --repeats 3
```

## P5

```bash
CUDA_VISIBLE_DEVICES=1 .venv_h3_runtime/bin/python tools/h3_5090/run_progressive.py --source-config /mnt/afs_1/charles/experiments/minimax_h3/official_prompts_20261101/configs/P5/H3-20.json --prompt-file /mnt/afs_1/charles/experiments/minimax_h3/official_prompts_20261101/prompts/05_ramen_i2va.txt --output experiments/h3_progressive/P5 --variants HHHH LLHH075 LLHH050 --task i2av --image /mnt/afs_1/charles/experiments/minimax_h3/official_prompts_20261101/sources/ramen_first.png --frames 192 --repeats 3
```

## P1_sp2

```bash
CUDA_VISIBLE_DEVICES=0,1 .venv_h3_runtime/bin/python -m torch.distributed.run --standalone --nproc_per_node=2 tools/h3_5090/run_progressive.py --sp 2 --source-config /mnt/afs_1/charles/experiments/minimax_h3/official_prompts_20261101/configs/P1/H3-20.json --prompt-file /mnt/afs_1/charles/experiments/minimax_h3/official_prompts_20261101/prompts/01_starship_t2va.txt --output experiments/h3_progressive/P1_sp2 --variants HHHH LLHH050 LLHH075 --repeats 3
```

## P2_ablation

```bash
CUDA_VISIBLE_DEVICES=1 .venv_h3_runtime/bin/python tools/h3_5090/run_progressive.py --source-config /mnt/afs_1/charles/experiments/minimax_h3/official_prompts_20261101/configs/P2/H3-20.json --prompt-file /mnt/afs_1/charles/experiments/minimax_h3/official_prompts_20261101/prompts/02_bakery_t2va.txt --output experiments/h3_progressive/P2_ablation --variants HHHH HHH LLHH050FRESH LHHH075FRESH DPCACHE3 --repeats 3
```

## FL2AV

```bash
CUDA_VISIBLE_DEVICES=0 .venv_h3_runtime/bin/python tools/h3_5090/run_progressive.py --source-config configs/minimax_h3/5090/control90_fl2av.json --prompt-file /mnt/afs_1/charles/experiments/minimax_h3/consistent_20261022/MiniMax_H3_consistent_inputs_20261022/inputs/prompt.txt --output experiments/h3_progressive/FL2AV --variants HHHH LHHH075 LLHH050 --task fl2av --image /mnt/afs_1/charles/experiments/minimax_h3/consistent_20261022/MiniMax_H3_consistent_inputs_20261022/inputs/first_frame.png --last-frame /mnt/afs_1/charles/experiments/minimax_h3/consistent_20261022/MiniMax_H3_consistent_inputs_20261022/inputs/last_frame.png --seed 42 --frames 124 --repeats 3
```

## P2_ablation_confirm

```bash
CUDA_VISIBLE_DEVICES=1 .venv_h3_runtime/bin/python tools/h3_5090/run_progressive.py --source-config /mnt/afs_1/charles/experiments/minimax_h3/official_prompts_20261101/configs/P2/H3-20.json --prompt-file /mnt/afs_1/charles/experiments/minimax_h3/official_prompts_20261101/prompts/02_bakery_t2va.txt --output experiments/h3_progressive/P2_ablation_confirm --variants HHHH HHH LLHH050FRESH LHHH075FRESH DPCACHE3 --repeats 3
```
