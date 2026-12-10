#!/usr/bin/env bash
set -euo pipefail
cd /mnt/afs_1/charles/codes/5090/LightX2V-main
RUNTIME=/mnt/afs_1/charles/codes/5090/LightX2V-main/.venv_h3_runtime/bin/python
WORK=/mnt/afs_1/charles/experiments/context_confirm_guide_20261202
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 MASTER_ADDR=127.0.0.1 MASTER_PORT=29915 RANK=0 WORLD_SIZE=1 LOCAL_RANK=0 "$RUNTIME" "$WORK/run_closed.py" --point 1 --repeats 3 > "$WORK/closed_point1_resumed.log" 2>&1
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 MASTER_ADDR=127.0.0.1 MASTER_PORT=29919 RANK=0 WORLD_SIZE=1 LOCAL_RANK=0 "$RUNTIME" "$WORK/run_closed.py" --point 1 --repeats 1 --ids I02_FACE F01_CLAP --seeds 0 --methods dense HHH freeze first guide joint > "$WORK/closed_mechanism.log" 2>&1
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 MASTER_ADDR=127.0.0.1 MASTER_PORT=29916 RANK=0 WORLD_SIZE=1 LOCAL_RANK=0 "$RUNTIME" "$WORK/run_closed.py" --point 0 --repeats 1 --methods first joint > "$WORK/closed_point0.log" 2>&1
CUDA_VISIBLE_DEVICES=0 OMP_NUM_THREADS=8 MASTER_ADDR=127.0.0.1 MASTER_PORT=29917 RANK=0 WORLD_SIZE=1 LOCAL_RANK=0 "$RUNTIME" "$WORK/run_closed.py" --point 2 --repeats 1 --methods first joint > "$WORK/closed_point2.log" 2>&1
bash "$WORK/final_evaluate.sh" > "$WORK/final_evaluate.log" 2>&1
