"""Run the H3 step-level JEV proxy experiments.

This is deliberately a local, untrained controller. It makes one decision at
the first attention call of each denoising step and applies that ratio to all
H3 blocks. It is not a JEV checkpoint or an external JEV API.
"""

import copy
import json
import os
import subprocess
import time
from pathlib import Path

from run_h3_frontier_study import BASE_CONFIG, INPUTS, PYTHON, RESEARCH, ROOT

EXP = Path("/mnt/afs_1/charles/experiments/minimax_h3/frontier_jev_proxy_20261023_v4")


def read(path, default=None):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def environment():
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES="0",
        RANK="0",
        LOCAL_RANK="0",
        WORLD_SIZE="1",
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT="29621",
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
    env.pop("CUDA_LAUNCH_BLOCKING", None)
    env.pop("CUDA_DEVICE_MAX_CONNECTIONS", None)
    return env


def main():
    EXP.mkdir(parents=True, exist_ok=True)
    (EXP / "configs").mkdir(exist_ok=True)
    (EXP / "runs").mkdir(exist_ok=True)
    base = json.loads(BASE_CONFIG.read_text())
    cases = [
        ("jev_proxy_step_rule_t015", 0.15, "JEV 代理：每个 denoising step 一次决策，全层共享 keep ratio；阈值 0.15"),
        ("jev_proxy_step_rule_t04", 0.40, "JEV 代理：每个 denoising step 一次决策，全层共享 keep ratio；阈值 0.40，探索性"),
    ]
    (EXP / "plan.json").write_text(
        json.dumps(
            [
                {
                    "name": n,
                    "threshold": t,
                    "note": note,
                    "repeats": 1,
                    "controller": "untrained_step_rule_proxy",
                    "decision_scope": "once_per_denoising_step_all_blocks",
                    "audio_video_feature": "unavailable_in_attention_hook; explicit fallback",
                }
                for n, t, note in cases
            ],
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    env = environment()
    summary = read(EXP / "summary.json", [])
    for name, threshold, note in cases:
        if any(row.get("name") == name for row in summary):
            continue
        config = copy.deepcopy(base)
        config["research_frontier_router"] = {
            "mode": "step_rule" if threshold == 0.15 else "step_rule_t04",
            "threshold": threshold,
            "dense_sparsity": 0.90,
            "extra_sparse_sparsity": 0.95,
            "entropy_threshold": 2.5,
        }
        config_path = EXP / "configs" / f"{name}.json"
        config_path.write_text(json.dumps(config, ensure_ascii=False, indent=2) + "\n")
        run_dir = EXP / "runs" / name
        started = time.time()
        print("JEV_PROXY_BEGIN " + name, flush=True)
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
            "threshold": threshold,
            "note": note,
            "status": metrics.get("status", "failed_before_metrics"),
            "exit_code": proc.returncode,
            "process_wall_s": time.time() - started,
            "error": metrics.get("error"),
        }
        summary.append(row)
        (EXP / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        print("JEV_PROXY_END " + json.dumps(row, ensure_ascii=False), flush=True)
        if proc.returncode or row["status"] != "complete":
            raise RuntimeError(row)
    (EXP / "done.json").write_text(json.dumps({"status": "complete", "cases": len(summary)}, indent=2) + "\n")
    print("JEV_PROXY_FINISHED", flush=True)


if __name__ == "__main__":
    main()
