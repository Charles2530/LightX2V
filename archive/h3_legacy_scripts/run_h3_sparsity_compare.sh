#!/usr/bin/env bash
set -euo pipefail
ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN=/mnt/afs_1/charles/envs/lightx2v-cu130/bin/python
BASE="${BASE:-/mnt/afs_1/charles/experiments/minimax_h3/sparsity_compare_$(date +%Y%m%d_%H%M%S)}"
RUNTIME=/mnt/afs_1/charles/experiments/minimax_h3/report_20261021/runtime
cd "$ROOT"
mkdir -p "$BASE"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 MASTER_ADDR=127.0.0.1 MASTER_PORT=29595
export DTYPE=BF16 SENSITIVE_LAYER_DTYPE=FP32 PROFILING_DEBUG_LEVEL=2
export TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
export PYTHONPATH="$RUNTIME:$ROOT/vendor:$ROOT/vendor/sparge_attn_cu130_current_stream:$ROOT/vendor/lxk_clean:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
unset CUDA_LAUNCH_BLOCKING CUDA_DEVICE_MAX_CONNECTIONS
for ratio in 0.85 0.90; do
  "$PYTHON_BIN" -u run_h3_sparsity_compare.py --sparsity "$ratio" --output-dir "$BASE/sla_$ratio" \
    2>&1 | tee "$BASE/sla_$ratio.log"
done
