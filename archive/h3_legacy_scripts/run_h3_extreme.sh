#!/usr/bin/env bash
set -euo pipefail

ROOT="/mnt/afs_1/charles/codes/5090/LightX2V-main"
PYTHON_BIN="/mnt/afs_1/charles/envs/lightx2v-cu130/bin/python"
MODEL_PATH="/mnt/afs_1/charles/models/MiniMax-H3-root"
CONFIG_SOURCE="$ROOT/configs/minimax_h3/dmd/minimax_h3_fp8_4step_5090_vae_fp8_sla_single.json"
EXPERIMENT_ROOT="/mnt/afs_1/charles/experiments/minimax_h3"
OUTPUT_PREFIX="${OUTPUT_PREFIX:-$EXPERIMENT_ROOT/output_sla_qwenfp8_merged}"
PROMPT_FILE="${PROMPT_FILE:-$ROOT/prompt_h3.txt}"
VENDOR_ROOT="$ROOT/vendor"

cd "$ROOT"

for required_path in \
    "$CONFIG_SOURCE" \
    "$PROMPT_FILE" \
    "$VENDOR_ROOT/sitecustomize.py" \
    "$VENDOR_ROOT/sparge_attn_cu130_current_stream" \
    "$VENDOR_ROOT/lxk_clean"; do
    if [[ ! -e "$required_path" ]]; then
        echo "Missing required experiment path: $required_path" >&2
        exit 1
    fi
done

export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export RANK=0
export LOCAL_RANK=0
export WORLD_SIZE=1
export MASTER_ADDR=127.0.0.1
export MASTER_PORT="${MASTER_PORT:-29593}"
export DTYPE=BF16
export SENSITIVE_LAYER_DTYPE=FP32
export PROFILING_DEBUG_LEVEL=2
export TOKENIZERS_PARALLELISM=false
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
export PYTORCH_ALLOC_CONF=expandable_segments:True

# The current-stream Sage2 extension fixes the cross-stream race without
# serializing all CUDA work through CUDA_DEVICE_MAX_CONNECTIONS=1.
unset CUDA_DEVICE_MAX_CONNECTIONS CUDA_LAUNCH_BLOCKING
# The compatibility shim lives in the repository so this run has no /tmp
# dependency. It only fills the missing Qwen3-VL processor method when needed.
export PYTHONPATH="$VENDOR_ROOT:$VENDOR_ROOT/sparge_attn_cu130_current_stream:$VENDOR_ROOT/lxk_clean:$ROOT${PYTHONPATH:+:$PYTHONPATH}"

export H3_ROOT="$ROOT"
export H3_MODEL_PATH="$MODEL_PATH"
export H3_CONFIG="$CONFIG_SOURCE"
export H3_EXPERIMENT_ROOT="$EXPERIMENT_ROOT"
export H3_OUTPUT_PREFIX="$OUTPUT_PREFIX"
export H3_PROMPT_FILE="$PROMPT_FILE"

# The module CLI owns one request per process. Run it twice so the two samples
# use exactly the same model/config/extension setup and produce separate files.
mapfile -t PROMPTS < <(sed -e 's/[[:space:]]*$//' -e '/^[[:space:]]*$/d' "$PROMPT_FILE" | head -n 2)
if (( ${#PROMPTS[@]} == 0 )); then
    echo "Prompt file is empty: $PROMPT_FILE" >&2
    exit 1
elif (( ${#PROMPTS[@]} == 1 )); then
    PROMPTS[1]="${PROMPTS[0]}"
fi

run_sample() {
    local index="$1"
    local seed="$2"
    local prompt="$3"
    local output="${OUTPUT_PREFIX}_sample${index}_cu130.mp4"
    local started finished elapsed

    started="$(date +%s.%N)"
    echo "START_SAMPLE=${index} SEED=${seed} OUTPUT=${output}"
    "$PYTHON_BIN" -u -m lightx2v.infer \
        --model_cls minimax_h3 \
        --model-variant fl2av \
        --task fl2av \
        --model_path "$MODEL_PATH" \
        --config_json "$CONFIG_SOURCE" \
        --prompt "$prompt" \
        --image_path "$ROOT/assets/inputs/imgs/flf2v_input_first_frame-fs8.png" \
        --last_frame_path "$ROOT/assets/inputs/imgs/flf2v_input_last_frame-fs8.png" \
        --save_result_path "$output" \
        --seed "$seed"
    finished="$(date +%s.%N)"
    elapsed="$(awk -v start="$started" -v end="$finished" 'BEGIN { printf "%.3f", end - start }')"
    echo "SAMPLE_${index}_WALL_SECONDS=${elapsed}"
}

run_sample 1 42 "${PROMPTS[0]}"
run_sample 2 43 "${PROMPTS[1]}"
