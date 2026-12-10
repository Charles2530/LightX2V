"""Run a finite inference-parameter screen sequentially on one GPU."""

import argparse
import copy
import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
EXP = Path("/mnt/afs_1/charles/experiments/minimax_h3")
PYTHON = "/mnt/afs_1/charles/envs/lightx2v-cu130/bin/python"
VARIANTS = [
    ("sparse80", {"dynamic_sparse_attn_setting.sparsity_ratio": 0.80}, "fl2av", "仅稀疏率 80%"),
    ("sparse95", {"dynamic_sparse_attn_setting.sparsity_ratio": 0.95}, "fl2av", "仅稀疏率 95%"),
    ("steps8", {"infer_steps": 8}, "fl2av", "仅推理步数 8；复用 4 步蒸馏权重，探索性参数"),
    ("video_shift12", {"video_flow_shift": 12.0}, "fl2av", "仅视频 flow shift 12"),
    ("audio_shift1p5", {"audio_flow_shift": 1.5}, "fl2av", "仅音频 flow shift 1.5"),
    ("audio_shift6", {"audio_flow_shift": 6.0}, "fl2av", "仅音频 flow shift 6"),
    (
        "vae_original_offload",
        {"video_vae_quantized": False, "video_vae_quant_scheme": None, "video_vae_quantized_ckpt": None, "vae_encoder_conv_mode": "torch", "vae_cpu_offload": True},
        "fl2av",
        "原始视频 VAE + CPU offload；为单卡容量使用组合配置，非单参数因果消融",
    ),
    ("text_bf16", {"text_encoder_quantized": False, "text_encoder_quant_scheme": "Default", "text_encoder_quantized_ckpt": None}, "fl2av", "仅恢复 BF16 文本编码器，保留 block offload"),
    ("dit_eager", {"use_compile": False}, "fl2av", "仅关闭 DiT 编译，VAE 编译保留"),
    ("t2av_no_reference", {}, "t2av", "同 prompt 和 seed，移除冲突的鸟参考图；任务变更，速度不可与 FL2AV 严格比较"),
    (
        "dit_bf16_sla4",
        {
            "dit_quantized": False,
            "dit_quant_scheme": "Default",
            "dit_quantized_ckpt": None,
            "lora_dynamic_apply": False,
            "lora_merge_force_fp32": True,
            "lora_configs": [{"path": "/mnt/afs_1/charles/models/Minimax-h3-Turbo-SLA/minimax_h3_fl2v_turbo_4step_v0.1_768p_sla_bf16.safetensors", "strength": 1.0, "alpha": 128}],
        },
        "fl2av",
        "原始 BF16 DiT 加载时合并同一 SLA LoRA；4 步/85% 保留。合并舍入与预合并 FP8 也有差异",
    ),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, default=EXP / "inference_sweep_20261021")
    parser.add_argument("--prepare-only", action="store_true")
    parser.add_argument("--wait-for-initial-sweep", action="store_true")
    args = parser.parse_args()
    out = args.output_dir.resolve()
    if args.wait_for_initial_sweep:
        # A previously launched queue has its original ten-item plan in memory.
        # Resume only after that queue finishes; never launch two GPU workers.
        while True:
            try:
                prior_summary = json.loads((out / "summary.json").read_text())
            except (FileNotFoundError, json.JSONDecodeError):
                prior_summary = []
            if len(prior_summary) >= 10:
                break
            time.sleep(15)
        time.sleep(8)
    out.mkdir(parents=True, exist_ok=True)
    (out / "configs").mkdir(exist_ok=True)
    source = ROOT / "configs/minimax_h3/dmd/minimax_h3_fp8_4step_5090_vae_fp8_sla_single.json"
    base = json.loads(source.read_text())
    plan = []
    for name, changes, task, note in VARIANTS:
        config = copy.deepcopy(base)
        for key, value in changes.items():
            parts = key.split(".")
            target = config
            for part in parts[:-1]:
                target = target[part]
            target[parts[-1]] = value
        path = out / "configs" / (name + ".json")
        path.write_text(json.dumps(config, indent=2) + "\n")
        plan.append({"name": name, "changes": changes, "task": task, "note": note, "config": str(path)})
    (out / "plan.json").write_text(json.dumps(plan, ensure_ascii=False, indent=2) + "\n")
    if args.prepare_only:
        print(json.dumps(plan, ensure_ascii=False, indent=2), flush=True)
        return
    # The already running 85/90 experiment owns GPU 0 until both finish.
    prior = EXP / "sparsity_compare_20261021"
    while True:
        statuses = []
        for ratio in ("0.85", "0.90"):
            path = prior / ("sla_" + ratio) / "metrics.json"
            try:
                status = json.loads(path.read_text()).get("status")
            except (FileNotFoundError, json.JSONDecodeError):
                status = None
            if status == "failed":
                raise RuntimeError(f"Prior sparsity {ratio} failed; refusing overlapping GPU work")
            statuses.append(status)
        if statuses == ["complete", "complete"]:
            break
        time.sleep(15)
    # Allow the preceding process to finish CUDA cleanup.
    time.sleep(8)
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES="0",
        RANK="0",
        LOCAL_RANK="0",
        WORLD_SIZE="1",
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT="29596",
        DTYPE="BF16",
        SENSITIVE_LAYER_DTYPE="FP32",
        PROFILING_DEBUG_LEVEL="2",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="8",
        PYTORCH_ALLOC_CONF="expandable_segments:True",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    env["PYTHONPATH"] = ":".join(str(p) for p in [EXP / "report_20261021/runtime", ROOT / "vendor", ROOT / "vendor/sparge_attn_cu130_current_stream", ROOT / "vendor/lxk_clean", ROOT])
    for key in ("CUDA_LAUNCH_BLOCKING", "CUDA_DEVICE_MAX_CONNECTIONS"):
        env.pop(key, None)
    results = []
    for item in plan:
        name = item["name"]
        run = out / name
        metrics = run / "metrics.json"
        if run.exists():
            # Resume never overwrites prior evidence or silently repeats a failed run.
            result = json.loads(metrics.read_text()) if metrics.exists() else {"status": "incomplete"}
            results.append({**item, "status": result.get("status", "incomplete"), "resumed": True})
            continue
        print("SWEEP_BEGIN " + name, flush=True)
        started = time.time()
        with (out / (name + ".log")).open("w") as log:
            proc = subprocess.run(
                [PYTHON, "-u", str(ROOT / "run_h3_inference_ablation.py"), "--config", item["config"], "--label", name, "--task", item["task"], "--output-dir", str(run), "--repeats", "1"],
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        result = json.loads(metrics.read_text()) if metrics.exists() else {"status": "failed_before_metrics"}
        results.append({**item, "exit_code": proc.returncode, "process_wall_s": time.time() - started, "status": result.get("status", "incomplete"), "error": result.get("error")})
        (out / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
        print(f"SWEEP_END {name} exit={proc.returncode} status={result.get('status')}", flush=True)
    (out / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    print("SWEEP_FINISHED", flush=True)


if __name__ == "__main__":
    main()
