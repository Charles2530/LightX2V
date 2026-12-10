#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PYTHON_BIN=/mnt/afs_1/charles/envs/lightx2v-cu130/bin/python
MODEL_PATH=/mnt/afs_1/charles/models/MiniMax-H3-root
CONFIG="$ROOT/configs/minimax_h3/minimax_h3_bf16_29step_5090_compare.json"
RUN_DIR="${RUN_DIR:-/mnt/afs_1/charles/experiments/minimax_h3/fp_compare_$(date +%Y%m%d_%H%M%S)}"
PROMPT_FILE="${PROMPT_FILE:-$ROOT/prompt_h3.txt}"
mkdir -p "$RUN_DIR"
cd "$ROOT"
cp "$CONFIG" "$RUN_DIR/config.json"
cp "$PROMPT_FILE" "$RUN_DIR/prompt.txt"
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export RANK=0 LOCAL_RANK=0 WORLD_SIZE=1 MASTER_ADDR=127.0.0.1
export MASTER_PORT="${MASTER_PORT:-29594}"
export DTYPE=BF16 SENSITIVE_LAYER_DTYPE=FP32 PROFILING_DEBUG_LEVEL=2
export TOKENIZERS_PARALLELISM=false PYTORCH_ALLOC_CONF=expandable_segments:True
export OMP_NUM_THREADS=8
export PYTHONPATH="$ROOT/vendor:$ROOT/vendor/lxk_clean:$ROOT${PYTHONPATH:+:$PYTHONPATH}"
unset CUDA_LAUNCH_BLOCKING CUDA_DEVICE_MAX_CONNECTIONS
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
PROMPT="$(sed -e 's/[[:space:]]*$//' -e '/^[[:space:]]*$/d' "$RUN_DIR/prompt.txt" | head -n 1)"
[[ -n "$PROMPT" ]]
echo "RUN_DIR=$RUN_DIR"
trap 'rc=$?; echo "$rc" > "$RUN_DIR/exit_code"' EXIT

CACHE_DIR=/mnt/afs_1/charles/experiments/minimax_h3/adaln_cache/minimax_h3/fl2av_29steps_shift_12.0_3.0
if [[ -f "$CACHE_DIR/manifest.json" && -f "$CACHE_DIR/adaln_cache.safetensors" ]]; then
  echo "Reusing AdaLN cache: $CACHE_DIR" | tee "$RUN_DIR/cache.log"
else
  "$PYTHON_BIN" tools/cache_minimax_h3_adaln/cache_minimax_h3_adaln.py \
    --model_path "$MODEL_PATH" --config_json "$RUN_DIR/config.json" --model-variant fl2av \
    2>&1 | tee "$RUN_DIR/cache.log"
fi

started=$SECONDS
"$PYTHON_BIN" -u -m lightx2v.infer \
  --model_cls minimax_h3 --model-variant fl2av --task fl2av \
  --model_path "$MODEL_PATH" --config_json "$RUN_DIR/config.json" \
  --prompt "$PROMPT" \
  --image_path "$ROOT/assets/inputs/imgs/flf2v_input_first_frame-fs8.png" \
  --last_frame_path "$ROOT/assets/inputs/imgs/flf2v_input_last_frame-fs8.png" \
  --seed 42 --save_result_path "$RUN_DIR/bf16_29step_seed42.mp4" \
  2>&1 | tee "$RUN_DIR/infer.log"
echo "WALL_SECONDS=$((SECONDS-started))" | tee "$RUN_DIR/timing.txt"
