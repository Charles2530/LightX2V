#!/usr/bin/env bash
set -eo pipefail
B=$(dirname "$0")
R=$IDENTIFY_ROOT
grep -q 'exit=0' "$R/logs/pilot0.out"
for phase in 1 2; do
    nvidia-smi --query-gpu=index,uuid,memory.used,utilization.gpu --format=csv
    nvidia-smi --query-compute-apps=gpu_uuid,pid,process_name --format=csv
    PHASE=$phase bash "$B/launch.sh" 0 generate "phase$phase" & first=$!
    PHASE=$phase bash "$B/launch.sh" 1 generate "phase$phase" & second=$!
    failed=0
    wait "$first" || failed=1
    wait "$second" || failed=1
    if [[ $failed != 0 ]]; then exit 1; fi
    python "$B/live.py" | tee "$R/logs/phase$phase-summary.log"
done
for stage in decode score; do
    bash "$B/launch.sh" 0 "$stage" "$stage" & first=$!
    bash "$B/launch.sh" 1 "$stage" "$stage" & second=$!
    failed=0
    wait "$first" || failed=1
    wait "$second" || failed=1
    if [[ $failed != 0 ]]; then exit 1; fi
done
