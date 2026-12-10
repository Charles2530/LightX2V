"""Serial full-request SP2 follow-up after the single-card VAE batch exits."""

import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
S = ROOT / "experiments/h3_progressive/stage4"
while True:
    task = S / "task_vae_requests_sp1.json"
    if task.exists() and json.loads(task.read_text()).get("returncode") is not None:
        if json.loads(task.read_text())["returncode"] != 0:
            raise RuntimeError("Single-card request study failed")
        break
    time.sleep(5)
env = os.environ.copy()
env["CUDA_VISIBLE_DEVICES"] = "0,1"
command = [
    str(ROOT / ".venv_h3_runtime/bin/python"),
    str(ROOT / "tools/h3_5090/run_progressive_guarded.py"),
    "--record",
    str(S / "task_vae_requests_sp2.json"),
    "--devices",
    "GPU-a744b96f-a2a0-8a25-ca2d-4ee6774bc117",
    "GPU-9abc7d75-45fc-3dd8-5580-38d6688eacf8",
    "--",
    str(ROOT / ".venv_h3_runtime/bin/python"),
    "-m",
    "torch.distributed.run",
    "--standalone",
    "--nproc_per_node=2",
    str(S / "vae/request_study.py"),
    "--sp",
    "2",
]
with (S / "vae_requests_sp2.log").open("a") as log:
    subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, check=True)
