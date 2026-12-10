"""A more aggressive EAR routing screen after all full-video GPU work."""

import json
import os
import subprocess
import time

from run_h3_acceleration_study import EXP, OUT, PYTHON, RESEARCH, ROOT


def main():
    while not (OUT / "sage_followup_done.json").exists():
        time.sleep(15)
    time.sleep(10)
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="0", OMP_NUM_THREADS="8", MAX_JOBS="2", HF_HUB_OFFLINE="1", TRANSFORMERS_OFFLINE="1", CUDA_HOME=str(RESEARCH / "cuda13/nvidia/cu13"))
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
    env["PATH"] = env["CUDA_HOME"] + "/bin:" + env["PATH"]
    output = RESEARCH / "attention_bench_svg_aggressive.json"
    assert not output.exists(), "Preserve existing evidence"
    with (RESEARCH / "attention_bench_svg_aggressive.log").open("w") as log:
        p = subprocess.run(
            [
                PYTHON,
                "-u",
                str(ROOT / "bench_h3_attention_candidates.py"),
                "--capture",
                str(RESEARCH / "attention_capture/h3_step1_block0_heads.pt"),
                "--output",
                str(output),
                "--family",
                "svg",
                "--svg-top-p",
                "0.3",
                "0.5",
            ],
            cwd=ROOT,
            env=env,
            stdout=log,
            stderr=subprocess.STDOUT,
        )
    (OUT / "all_done.json").write_text(json.dumps({"status": "complete", "svg_aggressive_exit_code": p.returncode}) + "\n")


if __name__ == "__main__":
    main()
