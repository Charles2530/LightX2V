#!/usr/bin/env bash
set -euo pipefail
cd /mnt/afs_1/charles/experiments/context_confirm_guide_20261202
RUNTIME=/mnt/afs_1/charles/codes/5090/LightX2V-main/.venv_h3_runtime/bin/python
EVAL=/mnt/afs_1/charles/envs/vbench/bin/python
OMP_NUM_THREADS=8 "$RUNTIME" prepare_quality.py > prepare_quality_final.log 2>&1
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 "$RUNTIME" reference_baseline.py --test > reference_baseline_test.log 2>&1
OMP_NUM_THREADS=8 "$RUNTIME" prepare_controls.py > prepare_controls.log 2>&1
OMP_NUM_THREADS=8 "$RUNTIME" prepare_pilot_quality.py > prepare_pilot_quality.log 2>&1
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=8 MASTER_ADDR=127.0.0.1 MASTER_PORT=29918 RANK=0 WORLD_SIZE=1 LOCAL_RANK=0 "$RUNTIME" decode.py --ids I02_FACE_seed0 F01_CLAP_seed0 T04_TEXT_seed0 I03_ANIMAL_seed0 I05_SHIP_seed0 F04_SHIP_seed0 --phase replay > decode_controls.log 2>&1
OMP_NUM_THREADS=4 "$EVAL" musiq_reference_cpu.py > musiq_reference_cpu.log 2>&1
CUDA_VISIBLE_DEVICES=1 OMP_NUM_THREADS=4 "$RUNTIME" musiq_backend_check.py > musiq_backend_check.log 2>&1
CUDA_VISIBLE_DEVICES=1 H3_MINIMAL_MUSIQ=1 H3_QUALITY_DEVICE=cuda H3_QUALITY_WORKERS=1 OMP_NUM_THREADS=4 "$RUNTIME" quality_runner.py > quality_final.log 2>&1
OMP_NUM_THREADS=8 "$EVAL" extended_metrics.py > extended_metrics.log 2>&1
OMP_NUM_THREADS=4 "$EVAL" sync_eval.py > sync_eval.log 2>&1
OMP_NUM_THREADS=4 "$EVAL" texture_coverage.py > texture_coverage.log 2>&1
OMP_NUM_THREADS=4 "$RUNTIME" capacity_audit.py > capacity_audit.log 2>&1
OMP_NUM_THREADS=8 "$RUNTIME" heldout_mechanisms.py > heldout_mechanisms.log 2>&1
OMP_NUM_THREADS=8 "$RUNTIME" aggregate_results.py > aggregate_results.log 2>&1
OMP_NUM_THREADS=4 "$RUNTIME" quality_frontier.py > quality_frontier.log 2>&1
OMP_NUM_THREADS=4 "$RUNTIME" analyze_pilot.py > analyze_pilot_final.log 2>&1
OMP_NUM_THREADS=4 "$RUNTIME" paired_intervals.py > paired_intervals.log 2>&1
OMP_NUM_THREADS=4 "$RUNTIME" verify_paired.py > verify_paired.log 2>&1
OMP_NUM_THREADS=4 "$EVAL" figures.py > figures_final.log 2>&1
OMP_NUM_THREADS=4 "$EVAL" local_videos.py > local_videos.log 2>&1
OMP_NUM_THREADS=4 "$RUNTIME" verify_final.py > verification.log 2>&1
OMP_NUM_THREADS=4 "$EVAL" report.py > report.log 2>&1
OMP_NUM_THREADS=4 "$EVAL" conclusions.py > conclusions.log 2>&1
