"""Run inference-only adaptive-SLA schedules on the frozen H3 AV input."""

import copy
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PYTHON = "/mnt/afs_1/charles/envs/lightx2v-cu130/bin/python"
EXP = Path("/mnt/afs_1/charles/experiments/minimax_h3/frontier_20261022")
INPUTS = Path("/mnt/afs_1/charles/experiments/minimax_h3/consistent_20261022/MiniMax_H3_consistent_inputs_20261022/inputs")
BASE_CONFIG = Path("/mnt/afs_1/charles/experiments/minimax_h3/consistent_20261022/configs/sparse90_patch_lightvae.json")
RESEARCH = Path("/mnt/afs_1/charles/experiments/minimax_h3/research_20261021")


def read(path, default=None):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def main():
    EXP.mkdir(parents=True, exist_ok=True)
    (EXP / "configs").mkdir(exist_ok=True)
    (EXP / "runs").mkdir(exist_ok=True)
    base = json.loads(BASE_CONFIG.read_text())
    cases = [
        ("adaptive_95_90_85_75", [0.95, 0.90, 0.85, 0.75], "高噪声高稀疏，末步保护"),
        ("adaptive_95_90_90_85", [0.95, 0.90, 0.90, 0.85], "高噪声高稀疏，末两步保护"),
        ("adaptive_95_90_90_dense", [0.95, 0.90, 0.90, 0.00], "高噪声高稀疏，最后一步 dense guard"),
    ]
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES="0",
        RANK="0",
        LOCAL_RANK="0",
        WORLD_SIZE="1",
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT="29612",
        DTYPE="BF16",
        SENSITIVE_LAYER_DTYPE="FP32",
        PROFILING_DEBUG_LEVEL="2",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="8",
        PYTORCH_ALLOC_CONF="expandable_segments:True",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        MAX_JOBS="2",
        CUDA_HOME=str(RESEARCH / "cuda13/nvidia/cu13"),
    )
    env["PYTHONPATH"] = ":".join(
        str(p)
        for p in [
            RESEARCH / "sage3_runtime",
            RESEARCH / "flashinfer031_runtime",
            RESEARCH / "Sparse-VideoGen",
            EXP.parent / "report_20261021/runtime",
            ROOT / "vendor",
            ROOT / "vendor/sparge_attn_cu130_current_stream",
            ROOT / "vendor/lxk_clean",
            ROOT,
        ]
    )
    env["PATH"] = env["CUDA_HOME"] + "/bin:" + env["PATH"]
    for key in ("CUDA_LAUNCH_BLOCKING", "CUDA_DEVICE_MAX_CONNECTIONS"):
        env.pop(key, None)

    summary = read(EXP / "summary.json", [])
    for name, schedule, note in cases:
        existing = next((row for row in summary if row.get("name") == name), None)
        if existing:
            assert existing["status"] == "complete", f"Preserving failed attempt: {name}"
            continue
        config = copy.deepcopy(base)
        config["dynamic_sparse_attn_setting"]["sparsity_schedule"] = schedule
        config_path = EXP / "configs" / f"{name}.json"
        config_path.write_text(json.dumps(config, indent=2) + "\n")
        run_dir = EXP / "runs" / name
        print("FRONTIER_BEGIN " + name, flush=True)
        started = time.time()
        with (EXP / f"{name}.log").open("w") as log:
            proc = subprocess.run(
                [
                    PYTHON,
                    "-u",
                    str(ROOT / "run_h3_inference_ablation.py"),
                    "--config",
                    str(config_path),
                    "--label",
                    name,
                    "--task",
                    "fl2av",
                    "--output-dir",
                    str(run_dir),
                    "--repeats",
                    "1",
                    "--seed",
                    "42",
                    "--prompt-file",
                    str(INPUTS / "prompt.txt"),
                    "--first-frame",
                    str(INPUTS / "first_frame.png"),
                    "--last-frame",
                    str(INPUTS / "last_frame.png"),
                ],
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        metrics = read(run_dir / "metrics.json", {})
        row = {
            "name": name,
            "schedule": schedule,
            "note": note,
            "config": str(config_path),
            "status": metrics.get("status", "failed_before_metrics"),
            "exit_code": proc.returncode,
            "process_wall_s": time.time() - started,
            "error": metrics.get("error"),
        }
        summary.append(row)
        (EXP / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        print("FRONTIER_END " + json.dumps(row, ensure_ascii=False), flush=True)
        if proc.returncode or row["status"] != "complete":
            raise RuntimeError(f"frontier case failed: {name}")
    (EXP / "done.json").write_text(json.dumps({"status": "complete", "cases": len(summary)}, indent=2) + "\n")
    print("FRONTIER_FINISHED", flush=True)


if __name__ == "__main__":
    main()
