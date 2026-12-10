#!/usr/bin/env bash
set -euo pipefail
cd /mnt/afs_1/charles/experiments/context_repair_decision_20261201
export OPENBLAS_NUM_THREADS=8 OMP_NUM_THREADS=8
/mnt/afs_1/charles/envs/vbench/bin/python score_predictors.py > score.log 2>&1
/mnt/afs_1/charles/envs/vbench/bin/python make_jobs.py > jobs.log 2>&1
