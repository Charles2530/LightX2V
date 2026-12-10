"""Continue task-A controls only after the current bounded GPU batch exits."""

import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "experiments/h3_progressive"
S = WORK / "stage4"
task = S / "task_ctrl_part1.json"
deadline = time.monotonic() + 3500
while time.monotonic() < deadline:
    if task.exists() and json.loads(task.read_text()).get("returncode") is not None:
        if json.loads(task.read_text())["returncode"] != 0:
            raise RuntimeError("Part1 failed: inspect before retry")
        break
    time.sleep(5)
else:
    raise TimeoutError("Part1 not finished")
variants = ["SIGMA930", "SIGMA946", "SIGMA970", "SIGMA990", "MOTION_ONLY2", "MOTION_ONLY4"]
env = os.environ.copy()
env.update(CUDA_VISIBLE_DEVICES="0", MASTER_PORT="29762")
command = [
    str(ROOT / ".venv_h3_runtime/bin/python"),
    str(ROOT / "tools/h3_5090/run_progressive_guarded.py"),
    "--record",
    str(S / "task_ctrl_part2.json"),
    "--devices",
    "GPU-a744b96f-a2a0-8a25-ca2d-4ee6774bc117",
    "--",
    str(ROOT / ".venv_h3_runtime/bin/python"),
    str(WORK / "stage3/run_experiment.py"),
    "--output",
    str(S / "ctrl"),
    "--definitions",
    str(S / "variants.json"),
    "--variants",
    *variants,
    "--ids",
    "T01_P1",
    "T03_FACE",
    "T04_TEXT",
    "I01_P5",
    "I02_FACE",
    "F01_CLAP",
    "F05_STATIC_FACE",
    "--seeds",
    "0",
]
with (S / "ctrl_part2.log").open("a") as stream:
    subprocess.run(command, env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
(S / "ctrl_all_done.json").write_text(json.dumps({"exit": "complete", "n_variants": 12, "n_per_variant": 7}) + "\n")
