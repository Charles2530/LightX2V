"""Run B then C only after the A GPU batch exits; no cross-card interference."""

import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "experiments/h3_progressive"
S = WORK / "stage4"
python = str(ROOT / ".venv_h3_runtime/bin/python")
while True:
    task = S / "task_ctrl_part2_retry.json"
    if task.exists() and json.loads(task.read_text()).get("returncode") is not None:
        if json.loads(task.read_text())["returncode"] != 0:
            raise RuntimeError("A retry failed; inspect before continuing GPU system studies")
        break
    time.sleep(5)
commands = [
    ("sp2", {"CUDA_VISIBLE_DEVICES": "0,1"}, [python, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2", str(S / "sp2/run_study.py")]),
    ("vae", {"CUDA_VISIBLE_DEVICES": "0", "MASTER_PORT": "29768"}, [python, str(S / "vae/decode_study.py"), "--profile"]),
]
for label, extra, cmd in commands:
    env = os.environ.copy()
    env.update(extra)
    task = S / f"task_{label}.json"
    devices = ["GPU-a744b96f-a2a0-8a25-ca2d-4ee6774bc117"] + (["GPU-9abc7d75-45fc-3dd8-5580-38d6688eacf8"] if label == "sp2" else [])
    with (S / f"{label}.log").open("a") as log:
        result = subprocess.run(
            [python, str(ROOT / "tools/h3_5090/run_progressive_guarded.py"), "--record", str(task), "--devices", *devices, "--", *cmd], env=env, stdout=log, stderr=subprocess.STDOUT
        )
    if result.returncode:
        raise RuntimeError(label + " failed; original log and task retained")
    print("SYSTEM_STUDY_DONE", label, flush=True)
