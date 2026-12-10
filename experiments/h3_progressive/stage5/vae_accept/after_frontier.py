"""Run only the two authorized F replay batches after E screen releases GPUs."""

import json
import signal
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
STAGE = ROOT / "experiments/h3_progressive/stage5"
OUT = Path(__file__).resolve().parent
PYTHON = ROOT / ".venv_h3_runtime/bin/python"
sys.path.insert(0, str(ROOT))
from tools.runtime.gpu_watch import sample  # noqa: E402

devices = ["GPU-a744b96f-a2a0-8a25-ca2d-4ee6774bc117", "GPU-9abc7d75-45fc-3dd8-5580-38d6688eacf8"]
started = time.monotonic()
deadline = started + 3500
while True:
    resource_path = STAGE / "frontier/resources_screen.json"
    cleanup_path = STAGE / "frontier/cleanup_screen.json"
    if resource_path.exists() and cleanup_path.exists():
        resources = json.loads(resource_path.read_text())
        cleanup = json.loads(cleanup_path.read_text())
        if not resources.get("resources_clear") or cleanup.get("task_returncode") != 0:
            raise RuntimeError("E screen did not pass; F remains unstarted")
        gpus = sample(devices, 2)
        if all(not gpu["processes"] and gpu["memory_mib"] <= 256 and gpu["utilization_pct"] == 0 for gpu in gpus):
            break
    if time.monotonic() >= deadline:
        raise TimeoutError("E screen GPU handoff did not arrive within 3500 seconds")
    time.sleep(5)
(OUT / "gpu_handoff.json").write_text(json.dumps({"wait_start": started, "wait_end": time.monotonic(), "e_resources_clear": True, "e_returncode": 0, "gpu_idle": gpus}, indent=2) + "\n")
for index, source in enumerate(["HHHH", "HH"]):
    label = f"replay_{source}"
    command = [
        str(PYTHON),
        str(STAGE / "run_batch.py"),
        "--folder",
        str(OUT),
        "--label",
        label,
        "--visible",
        "0",
        "--port",
        str(29820 + index),
        "--",
        str(PYTHON),
        str(OUT / "replay.py"),
        "--sources",
        source,
        "--launch-record",
        "{TASK}",
        "--workload-record",
        "{WORK}",
    ]
    print("F_BATCH_START", label, flush=True)
    process = subprocess.Popen(command, cwd=ROOT)
    try:
        code = process.wait(timeout=3550)
    except BaseException:
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
            process.wait(timeout=30)
        raise
    if code:
        raise RuntimeError(f"{label} failed with exit {code}; later batches were not started")
    resource = json.loads((OUT / f"resources_{label}.json").read_text())
    cleanup = json.loads((OUT / f"cleanup_{label}.json").read_text())
    assert resource["resources_clear"] and cleanup["task_returncode"] == 0
    print("F_BATCH_COMPLETE", label, flush=True)
print("F_REPLAY_COMPLETE_GPU_RELEASED", flush=True)
