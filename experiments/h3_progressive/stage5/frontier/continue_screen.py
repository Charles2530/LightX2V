"""Resume E screening only after the timing task and its capture have exited."""

import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
python = ROOT / ".venv_h3_runtime/bin/python"
deadline = time.monotonic() + 3500
while time.monotonic() < deadline:
    task = HERE / "task_timing.json"
    if task.exists():
        data = json.loads(task.read_text())
        if data.get("returncode") is not None:
            if data["returncode"]:
                raise RuntimeError("Timing failed; inspect before screening")
            if (HERE / "resources_timing.json").exists() and json.loads((HERE / "resources_timing.json").read_text()).get("resources_clear"):
                break
    time.sleep(2)
else:
    raise TimeoutError("Timing/resource confirmation did not complete")
variants = list(json.loads((HERE / "variants.json").read_text()))
command = [
    str(python),
    "experiments/h3_progressive/stage5/run_batch.py",
    "--folder",
    str(HERE),
    "--label",
    "screen",
    "--visible",
    "0",
    "--port",
    "29802",
    "--",
    str(python),
    str(HERE / "run.py"),
    "--output",
    str(HERE / "screen"),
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
    "--launch-record",
    "{TASK}",
    "--workload-record",
    "{WORK}",
    "--capture-block",
    str(HERE.parent / "train_prepare/real_block_124.pt"),
]
subprocess.run(command, cwd=ROOT, check=True)
