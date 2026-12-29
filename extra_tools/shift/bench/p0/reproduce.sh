#!/usr/bin/env bash
set -eo pipefail
repo=$(cd "$(dirname "$0")/../../../.." && pwd)
cd "$repo"
export PATH=$repo/.venv/bin:$PATH
export X=$repo/extra_tools/shift B=$repo/extra_tools/shift/bench/p0
export R=${IDENTIFY_ROOT:-$X/results/h3_p0_$(date -u +%Y%m%d_%H%M%S)}
export IDENTIFY_ROOT=$R PRE=$X/results/h3_29 PR=$X/results/h3_projective_1229 PURE=$X/results/h3_pure_1229 E=$X/results/h3_minimax_1229/extension
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 HF_HUB_OFFLINE=1
mkdir -p "$R"/{logs,latent,budget,sources}
python "$B/prepare_cab.py"
CUDA_VISIBLE_DEVICES='' python "$B/unit.py" | tee "$R/logs/unit.log"
CUDA_VISIBLE_DEVICES='' python "$B/cab_unit.py" | tee "$R/logs/cab_unit.log"
nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv
nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv
PILOT=1 PHASE=1 bash "$B/launch.sh" 0 generate pilot | tee "$R/logs/startpilot.log"
bash "$B/pair.sh" | tee "$R/logs/pair.log"
CUDA_VISIBLE_DEVICES='' python "$B/eval_pairs.py" | tee "$R/logs/summary.log"
CUDA_VISIBLE_DEVICES='' python "$B/verify.py" | tee "$R/logs/verify.log"
bash "$B/launch.sh" 0 cache_check cache & first=$!
bash "$B/launch.sh" 1 cache_check cache & second=$!
failed=0
wait "$first" || failed=1
wait "$second" || failed=1
exit "$failed"
