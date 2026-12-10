"""Finite, single-GPU training-free acceleration experiments after prior queue."""

import copy
import json
import os
import subprocess
import sys
import time

from run_h3_inference_sweep import EXP, PYTHON, ROOT

OUT = EXP / "acceleration_20261021"
RESEARCH = EXP / "research_20261021"


def read(path, default=None):
    try:
        return json.loads(path.read_text())
    except (FileNotFoundError, json.JSONDecodeError):
        return default


def main():
    OUT.mkdir(exist_ok=True)
    (OUT / "configs").mkdir(exist_ok=True)
    followup = "--vision-patch-followup" in sys.argv
    sage_followup = "--sage3-vae-followup" in sys.argv
    if sage_followup:
        while not (OUT / "followup_done.json").exists():
            time.sleep(15)
        time.sleep(10)
    if followup:
        while not (OUT / "done.json").exists():
            time.sleep(15)
        time.sleep(10)
    while len(read(EXP / "inference_sweep_20261021/summary.json", [])) < 11:
        time.sleep(15)
    time.sleep(10)
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES="0",
        RANK="0",
        LOCAL_RANK="0",
        WORLD_SIZE="1",
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT="29597",
        DTYPE="BF16",
        SENSITIVE_LAYER_DTYPE="FP32",
        PROFILING_DEBUG_LEVEL="2",
        TOKENIZERS_PARALLELISM="false",
        OMP_NUM_THREADS="8",
        PYTORCH_ALLOC_CONF="expandable_segments:True",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )
    env["PYTHONPATH"] = ":".join(
        str(p)
        for p in [
            RESEARCH / "sage3_runtime",
            RESEARCH / "flashinfer031_runtime",
            RESEARCH / "Sparse-VideoGen",
            EXP / "report_20261021/runtime",
            ROOT / "vendor",
            ROOT / "vendor/sparge_attn_cu130_current_stream",
            ROOT / "vendor/lxk_clean",
            ROOT,
        ]
    )
    env["CUDA_HOME"] = str(RESEARCH / "cuda13/nvidia/cu13")
    env["PATH"] = env["CUDA_HOME"] + "/bin:" + env["PATH"]
    env["MAX_JOBS"] = "2"
    for key in ("CUDA_LAUNCH_BLOCKING", "CUDA_DEVICE_MAX_CONNECTIONS"):
        env.pop(key, None)
    base = read(ROOT / "configs/minimax_h3/dmd/minimax_h3_fp8_4step_5090_vae_fp8_sla_single.json")
    results = read(OUT / "summary.json", [])

    def run(name, changes, note, repeats=1):
        if any(r["name"] == name for r in results):
            return read(OUT / name / "metrics.json", {})
        config = copy.deepcopy(base)
        for key, value in changes.items():
            target = config
            parts = key.split(".")
            for part in parts[:-1]:
                target = target[part]
            target[parts[-1]] = value
        path = OUT / "configs" / (name + ".json")
        path.write_text(json.dumps(config, indent=2) + "\n")
        row = {"name": name, "changes": changes, "note": note, "repeats": repeats}
        print("ACCEL_BEGIN " + name, flush=True)
        started = time.time()
        with (OUT / (name + ".log")).open("w") as log:
            proc = subprocess.run(
                [PYTHON, "-u", str(ROOT / "run_h3_inference_ablation.py"), "--config", str(path), "--label", name, "--output-dir", str(OUT / name), "--repeats", str(repeats)],
                env=env,
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        metrics = read(OUT / name / "metrics.json", {})
        row.update(exit_code=proc.returncode, process_wall_s=time.time() - started, status=metrics.get("status", "failed_before_metrics"), error=metrics.get("error"))
        results.append(row)
        (OUT / "summary.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
        print("ACCEL_END " + name + " " + row["status"], flush=True)
        return metrics

    run(
        "text_model_offload",
        {"text_encoder_offload_granularity": "model", "vae_cpu_offload": True, "dit_prepost_resident": False},
        "FP8 文本编码器整模型 offload；同时 offload VAE 和 DiT pre/post 以适应单卡。组合配置",
    )
    run("steps3", {"infer_steps": 3}, "同一 4 步蒸馏权重改为 3 步；探索提速，可能失配/退化")
    while not (RESEARCH / "runtime_ready.json").exists():
        time.sleep(15)
    capture = RESEARCH / "attention_capture/h3_step1_block0_heads.pt"
    for family in ("sage", "svg"):
        output = RESEARCH / ("attention_bench_" + family + ".json")
        if output.exists():
            previous = read(output, {})
            retry_svg = followup and family == "svg" and any(t.get("name") == "svg_ear_all_blocks_smoke" and t.get("status") == "failed" for t in previous.get("tests", []))
            if retry_svg and not (RESEARCH / "attention_bench_svg_initial.json").exists():
                output.rename(RESEARCH / "attention_bench_svg_initial.json")
                (RESEARCH / "attention_bench_svg.log").rename(RESEARCH / "attention_bench_svg_initial.log")
            else:
                continue
        print("KERNEL_BEGIN " + family, flush=True)
        with (RESEARCH / ("attention_bench_" + family + ".log")).open("w") as log:
            proc = subprocess.run(
                [PYTHON, "-u", str(ROOT / "bench_h3_attention_candidates.py"), "--capture", str(capture), "--output", str(output), "--family", family],
                env=env,
                cwd=ROOT,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        if proc.returncode:
            result = read(output, {})
            result.update(status="process_failed", exit_code=proc.returncode)
            output.write_text(json.dumps(result, indent=2) + "\n")
        print("KERNEL_END " + family + " exit=" + str(proc.returncode), flush=True)
    tests = read(RESEARCH / "attention_bench_sage.json", {}).get("tests", [])
    sage_ok = any(t["name"] == "sage3_dense_smoke" and t["status"] == "pass" for t in tests)
    decisions = []
    if sage_ok:
        vae = run("vae_sage3", {"vae_attn_type": "sage_attn3"}, "仅将视频 VAE 注意力换为 SageAttention3 FP4 dense")
        sparse = next((t for t in tests if t["name"] == "sage2_sparse85" and t["status"] == "complete"), None)
        dense = next((t for t in tests if t["name"] == "sage3_dense" and t["status"] == "complete"), None)
        if sparse and dense and dense["median_s"] <= 1.5 * sparse["median_s"]:
            run("dit_sage3_dense", {"attn_type": "sage_attn3"}, "4 步 FP8 合并权重不变，DiT 改 Sage3 FP4 dense；移除 SLA 稀疏，非原始模型")
        else:
            decisions.append({"candidate": "dit_sage3_dense", "decision": "not_full_video", "reason": "真实 QKV 内核未达到相对 Sage2 85% 的 1.5 倍耗时以内，或内核测试失败"})
        if vae.get("status") == "complete":
            run("sparse90_vae_sage3", {"vae_attn_type": "sage_attn3", "dynamic_sparse_attn_setting.sparsity_ratio": 0.90}, "90% SLA + SageAttention3 VAE；正式重复 3 次验证组合效果", repeats=3)
    else:
        decisions.append({"candidate": "sage3_full_video", "decision": "not_run", "reason": "小形状正确性测试失败"})
    (OUT / "decisions.json").write_text(json.dumps(decisions, ensure_ascii=False, indent=2) + "\n")
    if followup:
        measured = [r for r in read(OUT / "steps3/metrics.json", {}).get("requests", []) if r["measured"]]
        patch_times = measured[0]["profiles"].get("Conditioner patch embedding", []) if measured else []
        patch_decision = {"observed_patch_time_s": sum(patch_times)}
        if sum(patch_times) > 1.0:
            candidate = run("vision_patch_linear", {"research_vision_patch_linear": True}, "仅将视觉塔整块 Conv3d patch 投影等价改写为 Linear，权重不变；预热内先验证真实输入数值误差")
            if candidate.get("status") == "complete":
                run(
                    "sparse90_vision_patch_linear",
                    {"research_vision_patch_linear": True, "dynamic_sparse_attn_setting.sparsity_ratio": 0.90},
                    "90% SLA + 视觉 patch Linear；保留原 Sage2 VAE，正式重复 3 次",
                    repeats=3,
                )
            patch_decision["decision"] = candidate.get("status")
        else:
            patch_decision["decision"] = "not_run_patch_projection_not_a_material_bottleneck"
        (OUT / "vision_patch_decision.json").write_text(json.dumps(patch_decision, indent=2) + "\n")
        (OUT / "followup_done.json").write_text(json.dumps({"status": "complete", "cases": len(results)}) + "\n")
    if sage_followup:
        run("vae_sage3_enabled", {"vae_attn_type": "sage_attn3"}, "在 H3 VAE 校验列表接通既有 Sage3 后端后重试；仅 VAE 注意力切换，原失败保留")
        (OUT / "sage_followup_done.json").write_text(json.dumps({"status": "complete", "cases": len(results)}) + "\n")
    (OUT / "done.json").write_text(json.dumps({"status": "complete", "cases": len(results)}) + "\n")
    print("ACCEL_FINISHED", flush=True)


if __name__ == "__main__":
    main()
