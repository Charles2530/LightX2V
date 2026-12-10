"""Bounded, serial video ablations on the locked seven-prompt subset."""

import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
S = ROOT / "experiments/h3_progressive/stage3"
selection = json.loads((S / "ablation_base.json").read_text())
base = selection["variant"]
variants = [base + "_" + suffix for suffix in ["BUMP005", "BUMP010", "BLUR", "FULLCOND"]]
ids = ["T01_P1", "T03_FACE", "T04_TEXT", "I01_P5", "I02_FACE", "F01_CLAP", "F05_STATIC_FACE"]
env = os.environ.copy()
env.update(CUDA_VISIBLE_DEVICES="0", MASTER_PORT="29746")
remaining = [variant for variant in variants if len(list((S / "ablations" / variant).glob("*/seed_0/metrics.json"))) != 7]
if remaining:
    command = [
        str(ROOT / ".venv_h3_runtime/bin/python"),
        str(ROOT / "tools/h3_5090/run_progressive_guarded.py"),
        "--record",
        str(S / "task_video_ablations_remaining.json"),
        "--devices",
        "GPU-a744b96f-a2a0-8a25-ca2d-4ee6774bc117",
        "--",
        str(ROOT / ".venv_h3_runtime/bin/python"),
        str(S / "run_experiment.py"),
        "--output",
        str(S / "ablations"),
        "--definitions",
        str(S / "ablations.json"),
        "--variants",
        *remaining,
        "--ids",
        *ids,
        "--seeds",
        "0",
    ]
    with (S / "video_ablations_remaining.log").open("a") as stream:
        subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
(S / "video_ablations_done.json").write_text(json.dumps({"variants": variants, "n_per_variant": 7}) + "\n")
