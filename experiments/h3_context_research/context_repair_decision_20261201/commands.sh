#!/usr/bin/env bash
set -euo pipefail
cd /mnt/afs_1/charles/experiments/context_repair_decision_20261201
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
CPU=/mnt/afs_1/charles/envs/vbench/bin/python
GPU=/mnt/afs_1/charles/codes/5090/LightX2V-main/.venv_h3_runtime/bin/python
$CPU audit.py
$CPU risk.py
$CPU fit_predictors.py
$CPU score_predictors.py
$CPU supplement.py
$CPU error_intervals.py
$CPU make_jobs.py
$CPU diagnostic_jobs.py
# Select a freshly checked free GPU before executing the following single-rank command.
CUDA_VISIBLE_DEVICES=0 MASTER_ADDR=127.0.0.1 MASTER_PORT=29701 RANK=0 WORLD_SIZE=1 LOCAL_RANK=0 $GPU decode.py
$CPU evaluate.py --workers 4
$CPU sync_eval.py
$CPU aggregate.py
$CPU local_video.py
$CPU figures.py
$CPU region_figures.py
$CPU report.py
$CPU verify.py
