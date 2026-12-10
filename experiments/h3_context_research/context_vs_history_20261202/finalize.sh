#!/usr/bin/env bash
set -euo pipefail
cd /mnt/afs_1/charles/codes/5090/LightX2V-main
/mnt/afs_1/charles/envs/vbench/bin/python /mnt/afs_1/charles/experiments/context_vs_history_20261202/final/quality_runner.py > /mnt/afs_1/charles/experiments/context_vs_history_20261202/final/quality.log 2>&1 &
quality_pid=$!
/mnt/afs_1/charles/envs/vbench/bin/python /mnt/afs_1/charles/experiments/context_vs_history_20261202/final/extended_metrics.py > /mnt/afs_1/charles/experiments/context_vs_history_20261202/final/extended_metrics.log 2>&1 &
ext_pid=$!
/mnt/afs_1/charles/envs/vbench/bin/python /mnt/afs_1/charles/experiments/context_vs_history_20261202/final/sync_eval.py > /mnt/afs_1/charles/experiments/context_vs_history_20261202/final/sync_eval.log 2>&1 &
sync_pid=$!
/mnt/afs_1/charles/envs/vbench/bin/python /mnt/afs_1/charles/experiments/context_vs_history_20261202/final/local_videos.py > /mnt/afs_1/charles/experiments/context_vs_history_20261202/final/local_videos.log 2>&1
wait "$quality_pid"
wait "$ext_pid"
wait "$sync_pid"
/mnt/afs_1/charles/envs/vbench/bin/python /mnt/afs_1/charles/experiments/context_vs_history_20261202/final/quality_comparisons.py > /mnt/afs_1/charles/experiments/context_vs_history_20261202/final/quality_comparisons.log 2>&1
.venv_h3_runtime/bin/python /mnt/afs_1/charles/experiments/context_vs_history_20261202/final/coverage_by_region.py > /mnt/afs_1/charles/experiments/context_vs_history_20261202/final/coverage_by_region.log 2>&1
.venv_h3_runtime/bin/python /mnt/afs_1/charles/experiments/context_vs_history_20261202/final/aggregate.py > /mnt/afs_1/charles/experiments/context_vs_history_20261202/final/aggregate.log 2>&1
/mnt/afs_1/charles/envs/vbench/bin/python /mnt/afs_1/charles/experiments/context_vs_history_20261202/final/figures.py > /mnt/afs_1/charles/experiments/context_vs_history_20261202/final/figures.log 2>&1
OMP_NUM_THREADS=8 .venv_h3_runtime/bin/python /mnt/afs_1/charles/experiments/context_vs_history_20261202/final/verify.py > /mnt/afs_1/charles/experiments/context_vs_history_20261202/final/verification.log 2>&1
