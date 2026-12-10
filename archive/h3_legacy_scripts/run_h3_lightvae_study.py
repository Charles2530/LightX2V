"""Single-GPU official LightVAE decoder comparison after prior queues."""

import hashlib
import json
import os
import subprocess
import time
from pathlib import Path

from run_h3_inference_sweep import EXP, PYTHON, ROOT


def main():
    out = EXP / "acceleration_20261021"
    research = EXP / "research_20261021"
    ckpt = Path("/mnt/afs_1/charles/models/LightVAE/lightvae-lite-h3-decoder.safetensors")
    while not ckpt.exists() or not (out / "all_done.json").exists():
        time.sleep(15)
    digest = hashlib.file_digest(ckpt.open("rb"), "sha256").hexdigest()
    assert digest == "d060ad616a33f422fcb8395f525d6d71185b5ddb3e016b31cc210ba2c9c06ee9"
    (research / "lightvae_checkpoint_verified.json").write_text(json.dumps({"path": str(ckpt), "sha256": digest, "bytes": ckpt.stat().st_size}) + "\n")
    env = os.environ.copy()
    env.update(
        CUDA_VISIBLE_DEVICES="0",
        RANK="0",
        LOCAL_RANK="0",
        WORLD_SIZE="1",
        MASTER_ADDR="127.0.0.1",
        MASTER_PORT="29598",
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
    with (research / "lightvae_mapping_check.log").open("w") as log:
        subprocess.run([PYTHON, "-u", str(ROOT / "check_h3_lightvae.py")], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
    base = json.loads((ROOT / "configs/minimax_h3/dmd/minimax_h3_fp8_4step_5090_vae_fp8_sla_single.json").read_text())
    cases = [
        ("lightvae_decoder", {}, 1, "85% SLA，只替换官方 LightVAE 12 层解码器及 post_quant_conv；原 FP8 编码器保留；解码线性层 FP16、敏感层 FP32、Sage2"),
        (
            "sparse90_patch_lightvae",
            {"research_vision_patch_linear": True, "dynamic_sparse_attn_setting": {"sparsity_ratio": 0.90, "operator": "sage2"}},
            3,
            "90% SLA + 视觉 patch Linear + 官方 LightVAE 解码器，三次正式请求",
        ),
    ]
    for name, changes, repeats, note in cases:
        summary = json.loads((out / "summary.json").read_text())
        if any(r["name"] == name for r in summary):
            continue
        config = {**base, **changes, "research_lightvae_decoder": str(ckpt)}
        cfg = out / "configs" / f"{name}.json"
        cfg.write_text(json.dumps(config, indent=2) + "\n")
        print("LIGHTVAE_BEGIN " + name, flush=True)
        start = time.time()
        with (out / f"{name}.log").open("w") as log:
            proc = subprocess.run(
                [PYTHON, "-u", str(ROOT / "run_h3_inference_ablation.py"), "--config", str(cfg), "--label", name, "--output-dir", str(out / name), "--repeats", str(repeats)],
                cwd=ROOT,
                env=env,
                stdout=log,
                stderr=subprocess.STDOUT,
            )
        path = out / name / "metrics.json"
        metrics = json.loads(path.read_text()) if path.exists() else {}
        row = {
            "name": name,
            "changes": changes | {"research_lightvae_decoder": str(ckpt)},
            "repeats": repeats,
            "note": note,
            "exit_code": proc.returncode,
            "process_wall_s": time.time() - start,
            "status": metrics.get("status", "failed_before_metrics"),
            "error": metrics.get("error"),
        }
        summary.append(row)
        (out / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
        print("LIGHTVAE_END " + json.dumps(row, ensure_ascii=False), flush=True)
        if proc.returncode:
            raise RuntimeError("LightVAE case failed; inspect preserved log")
    (out / "lightvae_done.json").write_text(json.dumps({"status": "complete", "cases": [c[0] for c in cases]}) + "\n")


if __name__ == "__main__":
    main()
