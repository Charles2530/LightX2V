#!/usr/bin/env bash
set -euo pipefail
cd /mnt/afs_1/charles/experiments/context_confirm_guide_20261202
RUNTIME=/mnt/afs_1/charles/codes/5090/LightX2V-main/.venv_h3_runtime/bin/python
EVAL=/mnt/afs_1/charles/envs/vbench/bin/python
OMP_NUM_THREADS=4 "$RUNTIME" capacity_audit.py > capacity_audit.log 2>&1
OMP_NUM_THREADS=8 "$RUNTIME" heldout_mechanisms.py > heldout_mechanisms_final.log 2>&1
OMP_NUM_THREADS=4 "$EVAL" conclusions.py > conclusions_final.log 2>&1
