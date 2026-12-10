"""Run the authorized SP1/SP2 stacked requests after E full releases GPUs."""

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
    resources = STAGE / "frontier/resources_full_HHH_t.json"
    cleanup = STAGE / "frontier/cleanup_full_HHH_t.json"
    if resources.exists() and cleanup.exists():
        resource = json.loads(resources.read_text())
        clean = json.loads(cleanup.read_text())
        if not resource.get("resources_clear") or clean.get("task_returncode") != 0 or not clean.get("task_process_exited"):
            raise RuntimeError("E full did not pass; F stacked requests remain unstarted")
        gpus = sample(devices, 2)
        if all(not gpu["processes"] and gpu["memory_mib"] <= 256 and gpu["utilization_pct"] == 0 for gpu in gpus):
            break
    if time.monotonic() >= deadline:
        raise TimeoutError("E full handoff did not arrive within 3500 seconds")
    time.sleep(5)
(OUT / "gpu_handoff_requests.json").write_text(json.dumps({"wait_start": started, "wait_end": time.monotonic(), "e_full_resources_clear": True, "e_returncode": 0, "gpu_idle": gpus}, indent=2) + "\n")
for sp in [1, 2]:
    label = f"requests_sp{sp}"
    command = [str(PYTHON), str(STAGE / "run_batch.py"), "--folder", str(OUT), "--label", label, "--visible", "0" if sp == 1 else "0,1", "--port", str(29821 + sp), "--", str(PYTHON)]
    if sp == 2:
        command += ["-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2"]
    command += [str(OUT / "stacked_requests.py"), "--sp", str(sp), "--output", str(OUT / label), "--launch-record", "{TASK}", "--workload-record", "{WORK}"]
    print("F_STACKED_START", label, flush=True)
    process = subprocess.Popen(command, cwd=ROOT)
    try:
        code = process.wait(timeout=3550)
    except BaseException:
        if process.poll() is None:
            process.send_signal(signal.SIGINT)
            process.wait(timeout=30)
        raise
    if code:
        raise RuntimeError(f"{label} failed with exit {code}; later batches remain unstarted")
    resource = json.loads((OUT / f"resources_{label}.json").read_text())
    clean = json.loads((OUT / f"cleanup_{label}.json").read_text())
    assert resource["resources_clear"] and clean["task_returncode"] == 0
    print("F_STACKED_COMPLETE", label, flush=True)
print("F_STACKED_ALL_COMPLETE_GPU_RELEASED", flush=True)
