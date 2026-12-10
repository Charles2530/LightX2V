"""Run after corrected FULLCOND exits: same-process low-grid no-op check."""

import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
S = ROOT / "experiments/h3_progressive/stage3"
deadline = time.monotonic() + 1800
while time.monotonic() < deadline:
    task = S / "task_fullcond_fixed_retry.json"
    if task.exists() and json.loads(task.read_text()).get("returncode") == 0:
        break
    time.sleep(5)
else:
    raise TimeoutError("FULLCOND not exited")
env = os.environ.copy()
env.update(CUDA_VISIBLE_DEVICES="0", MASTER_PORT="29750")
command = [
    str(ROOT / ".venv_h3_runtime/bin/python"),
    str(ROOT / "tools/h3_5090/run_progressive_guarded.py"),
    "--record",
    str(S / "task_fullcond_matched.json"),
    "--devices",
    "GPU-a744b96f-a2a0-8a25-ca2d-4ee6774bc117",
    "--",
    str(ROOT / ".venv_h3_runtime/bin/python"),
    str(S / "run_experiment.py"),
    "--output",
    str(S / "fullcond_matched"),
    "--definitions",
    str(S / "ablations.json"),
    "--variants",
    "LLHH050",
    "LLHH050_FULLCOND",
    "--ids",
    "T01_P1",
    "--seeds",
    "0",
]
with (S / "fullcond_matched.log").open("a") as out:
    subprocess.run(command, env=env, stdout=out, stderr=subprocess.STDOUT, check=True)
import torch

root = S / "fullcond_matched"
a = torch.load(root / "LLHH050/T01_P1/seed_0/latents.pt", map_location="cpu", weights_only=True)
b = torch.load(root / "LLHH050_FULLCOND/T01_P1/seed_0/latents.pt", map_location="cpu", weights_only=True)
result = {"case": "T01_P1", "seed": 0, "same_process": True, "rows": {key: {"equal": torch.equal(a[key], b[key]), "max_abs_diff": float((a[key] - b[key]).abs().max())} for key in ["video", "audio"]}}
(root / "no_op_comparison.json").write_text(json.dumps(result, indent=2) + "\n")
print(result)
