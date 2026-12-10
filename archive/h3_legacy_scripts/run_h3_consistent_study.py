"""Repeat the inference experiment matrix with a frozen consistent AV input.

All GPU jobs are sequential on physical GPU 0. Existing completed results are
verified and reused; partial/failed attempts are never overwritten.
"""

import argparse
import copy
import fcntl
import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

from run_h3_inference_sweep import EXP, PYTHON, ROOT, VARIANTS


def write(path, data):
    temporary = path.with_suffix(path.suffix + ".partial")
    temporary.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    temporary.replace(path)


def environment():
    research = EXP / "research_20261021"
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES="0",
        RANK="0",
        LOCAL_RANK="0",
        WORLD_SIZE="1",
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT="29602",
        DTYPE="BF16",
        SENSITIVE_LAYER_DTYPE="FP32",
        PROFILING_DEBUG_LEVEL="2",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="8",
        PYTORCH_ALLOC_CONF="expandable_segments:True",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        MAX_JOBS="2",
        CUDA_HOME=str(research / "cuda13/nvidia/cu13"),
    )
    env["PYTHONPATH"] = ":".join(
        str(p)
        for p in [
            research / "sage3_runtime",
            research / "flashinfer031_runtime",
            research / "Sparse-VideoGen",
            EXP / "report_20261021/runtime",
            ROOT / "vendor",
            ROOT / "vendor/sparge_attn_cu130_current_stream",
            ROOT / "vendor/lxk_clean",
            ROOT,
        ]
    )
    env["PATH"] = env["CUDA_HOME"] + "/bin:" + env["PATH"]
    for key in ("CUDA_LAUNCH_BLOCKING", "CUDA_DEVICE_MAX_CONNECTIONS"):
        env.pop(key, None)
    return env


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=EXP / "consistent_20261022")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--cases", nargs="+", help="Optional subset for explicit recovery; completion still requires all cases.")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    for name in ("configs", "runs", "research"):
        (out / name).mkdir(parents=True, exist_ok=True)
    base = json.loads((ROOT / "configs/minimax_h3/dmd/minimax_h3_fp8_4step_5090_vae_fp8_sla_single.json").read_text())
    fp = json.loads((ROOT / "configs/minimax_h3/minimax_h3_bf16_29step_5090_compare.json").read_text())
    plan = []

    def case(name, changes, note, repeats=1, task="fl2av", original=False):
        config = copy.deepcopy(fp if original else base)
        for key, value in changes.items():
            target = config
            parts = key.split(".")
            for part in parts[:-1]:
                target = target[part]
            target[parts[-1]] = value
        path = out / "configs" / f"{name}.json"
        if path.exists():
            assert json.loads(path.read_text()) == config, f"Existing config differs: {name}"
        else:
            write(path, config)
        plan.append({"name": name, "changes": changes, "config": str(path), "note": note, "repeats": repeats, "task": task, "skip_full_shape_warmup": original, "original": original})

    case("bf16_29step", {}, "原始 BF16 29 步，无蒸馏 LoRA、无稀疏；CPU offload，未预热单次", original=True)
    case("sla85", {}, "4 步极端加速 85% 基准", repeats=3)
    case("sla90", {"dynamic_sparse_attn_setting.sparsity_ratio": 0.90}, "仅稀疏率改为 90%", repeats=3)
    for name, changes, task, note in VARIANTS:
        if name == "t2av_no_reference":
            note = "同新 prompt/seed，移除人物参考图；任务诊断，不能与 FL2AV 视为同条件速度对照"
        case(name, changes, note, task=task)
    case(
        "text_model_offload", {"text_encoder_offload_granularity": "model", "vae_cpu_offload": True, "dit_prepost_resident": False}, "整模型文本 offload + VAE offload + DiT pre/post 非驻留，组合策略"
    )
    case("steps3", {"infer_steps": 3}, "现有 4 步蒸馏权重改为 3 步，可能采样失配")
    case("vision_patch_linear", {"research_vision_patch_linear": True}, "85% + 相同权重的视觉 Conv3d patch 投影改写为 Linear")
    case("sparse90_vision_patch_linear", {"research_vision_patch_linear": True, "dynamic_sparse_attn_setting.sparsity_ratio": 0.90}, "90% + 视觉 patch Linear，保留原 FP8 VAE", repeats=3)
    case("vae_sage3_enabled", {"vae_attn_type": "sage_attn3"}, "仅视频 VAE 注意力换为 Sage3；DiT 仍为 SLA")
    light = "/mnt/afs_1/charles/models/LightVAE/lightvae-lite-h3-decoder.safetensors"
    case("lightvae_decoder", {"research_lightvae_decoder": light}, "85% + 官方 H3 LightVAE 12 层解码器，保留原编码器")
    case(
        "sparse90_patch_lightvae",
        {"research_vision_patch_linear": True, "dynamic_sparse_attn_setting.sparsity_ratio": 0.90, "research_lightvae_decoder": light},
        "90% + 视觉 patch Linear + H3 LightVAE 解码器",
        repeats=3,
    )
    write(out / "plan.json", plan)
    if args.prepare_only:
        print(json.dumps({"cases": len(plan), "output_dir": str(out)}, indent=2))
        return
    lock = (out / "queue.lock").open("w")
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    frozen = json.loads((out / "inputs/frozen.json").read_text())

    def verify_inputs():
        for name, expected in frozen["sha256"].items():
            assert hashlib.sha256((out / "inputs" / name).read_bytes()).hexdigest() == expected, f"Input changed: {name}"

    verify_inputs()
    selected = set(args.cases) if args.cases else {x["name"] for x in plan}
    assert selected <= {x["name"] for x in plan}
    summary = json.loads((out / "summary.json").read_text()) if (out / "summary.json").exists() else []
    env = environment()
    for item in plan:
        name = item["name"]
        if name not in selected:
            continue
        run = out / "runs" / name
        existing = next((r for r in summary if r["name"] == name), None)
        if existing:
            data = json.loads((run / "metrics.json").read_text())
            assert existing["status"] == "complete" and data["status"] == "complete", f"Failed attempt requires investigation: {name}"
            continue
        assert not run.exists(), f"Partial result requires investigation: {run}"
        verify_inputs()
        write(out / "queue_state.json", {"status": "running", "active_case": name, "completed": len(summary), "total": len(plan), "started_unix": time.time()})
        cmd = [
            PYTHON,
            "-u",
            str(ROOT / "run_h3_inference_ablation.py"),
            "--config",
            item["config"],
            "--label",
            name,
            "--task",
            item["task"],
            "--output-dir",
            str(run),
            "--repeats",
            str(item["repeats"]),
            "--seed",
            "42",
            "--prompt-file",
            str(out / "inputs/prompt.txt"),
            "--first-frame",
            str(out / "inputs/first_frame.png"),
            "--last-frame",
            str(out / "inputs/last_frame.png"),
        ]
        if item["skip_full_shape_warmup"]:
            cmd.append("--skip-full-shape-warmup")
        if name == "dit_eager":
            cmd += ["--capture-attention-dir", str(out / "research/attention_capture")]
        print("CASE_BEGIN " + name, flush=True)
        started = time.time()
        with (out / "runs" / f"{name}.log").open("w") as log:
            proc = subprocess.run(cmd, cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT)
        data = json.loads((run / "metrics.json").read_text()) if (run / "metrics.json").exists() else {}
        row = {**item, "status": data.get("status", "failed_before_metrics"), "exit_code": proc.returncode, "process_wall_s": time.time() - started, "error": data.get("error")}
        summary.append(row)
        write(out / "summary.json", summary)
        print("CASE_END " + json.dumps(row, ensure_ascii=False), flush=True)
        if proc.returncode or row["status"] != "complete":
            write(out / "queue_state.json", {"status": "failed", "active_case": name, "completed": len(summary) - 1, "total": len(plan)})
            raise RuntimeError(f"Failed {name}; preserving evidence for investigation")
    if len(summary) != len(plan):
        return
    capture = out / "research/attention_capture/h3_step1_block0_heads.pt"
    for family, extra in [("sage", []), ("svg", []), ("svg_aggressive", ["--svg-top-p", "0.3", "0.5"])]:
        result = out / "research" / f"attention_bench_{family}.json"
        if result.exists():
            assert json.loads(result.read_text()).get("status") == "complete"
            continue
        write(out / "queue_state.json", {"status": "running", "active_case": "attention_" + family, "completed": len(summary), "total": len(plan)})
        with result.with_suffix(".log").open("w") as log:
            proc = subprocess.run(
                [PYTHON, "-u", str(ROOT / "bench_h3_attention_candidates.py"), "--capture", str(capture), "--output", str(result), "--family", "sage" if family == "sage" else "svg", *extra],
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        assert proc.returncode == 0, f"Attention test failed: {family}"
    verify_inputs()
    write(out / "queue_state.json", {"status": "complete", "completed": len(summary), "total": len(plan)})
    write(out / "done.json", {"status": "complete", "cases": len(summary), "finished_unix": time.time()})
    print("CONSISTENT_STUDY_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
