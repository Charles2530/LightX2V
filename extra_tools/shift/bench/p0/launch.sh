#!/usr/bin/env bash
set -eo pipefail
repo=$(cd "$(dirname "$0")/../../../.." && pwd)
cd "$repo"
source ~/initial/bootstrap/env.sh >/dev/null 2>&1
track-env -t off
lightx2v_path=$repo
model_path=${MODEL:-$(realpath ../../models/MiniMax-H3-diffusers)}
source scripts/base/base.sh
export X=$repo/extra_tools/shift
export PRE=${PRE:-$X/results/h3_29} E=${E:-$X/results/h3_minimax_1229/extension}
export PR=${PR:-$X/results/h3_projective_1229} PURE=${PURE:-$X/results/h3_pure_1229}
export R=${IDENTIFY_ROOT:-$X/results/h3_p0_1229} B=$X/bench/p0
export DTYPE=BF16 SENSITIVE_LAYER_DTYPE=BF16 PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=6 OPENBLAS_NUM_THREADS=1 PROFILING_DEBUG_LEVEL=0
export MODEL=$model_path TRITON_CACHE_DIR=$X/cache/triton HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=$(nvidia-smi -i "$1" --query-gpu=uuid --format=csv,noheader)
mkdir -p "$R"/{logs,latent,budget}
log=$R/logs/${3:-$2}$1
exec > "$log.out" 2>&1
nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv
apps=$(nvidia-smi -i "$CUDA_VISIBLE_DEVICES" --query-compute-apps=gpu_uuid,pid,process_name --format=csv,noheader)
if [[ -n "$apps" ]]; then echo "busy $apps"; exit 44; fi
echo "$(date -u -Iseconds) $CUDA_VISIBLE_DEVICES $MODEL .venv/bin/python $B/$2.py $1"
trap 'echo "$(date -u -Iseconds) exit=$?"' EXIT
timeout -k 15 3500 .venv/bin/python -u "$B/$2.py" "$1" >"$log.log" 2>&1
