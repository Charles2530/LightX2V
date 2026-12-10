"""CPU metrics for serial full variants, each evaluator bounded independently."""

import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
S = ROOT / "experiments/h3_progressive/stage3"
deadline = time.monotonic() + 3400
while not (S / "ablation_selection.json").exists() and time.monotonic() < deadline:
    time.sleep(5)
if not (S / "ablation_selection.json").exists():
    raise TimeoutError("Full shortlist not locked")
selection = json.loads((S / "selection.json").read_text())
env = os.environ.copy()
env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="8", OPENBLAS_NUM_THREADS="8")
for name in selection["selected_for_full"]:
    command = [
        str(ROOT / ".venv_h3_runtime/bin/python"),
        str(S / "eval_ready.py"),
        "--source",
        str(S / "full"),
        "--output",
        str(S / "full_eval"),
        "--variants",
        name,
        "--expected",
        "48",
        "--wait-seconds",
        "3400",
    ]
    subprocess.run(command, env=env, check=True)
(S / "full_metrics_done.json").write_text(json.dumps({"variants": selection["selected_for_full"], "samples_per_variant": 48}) + "\n")
