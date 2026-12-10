"""Wait for completed corrected ablations, lock shortlist, run serial full batches."""

import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
S = ROOT / "experiments/h3_progressive/stage3"
python = str(ROOT / ".venv_h3_runtime/bin/python")
deadline = time.monotonic() + 3400
while time.monotonic() < deadline:
    task = S / "task_fullcond_fixed_retry.json"
    done = S / "ablations_eval/LLHH050_FULLCOND/done.json"
    if task.exists() and json.loads(task.read_text()).get("returncode") == 0 and done.exists() and (S / "fullcond_matched/no_op_comparison.json").exists():
        break
    time.sleep(5)
else:
    raise TimeoutError("Corrected FULLCOND ablation/metrics not completed")
for command in [
    ["report.py", "--source", str(S / "ablations"), "--metrics", str(S / "ablations_eval"), "--output", str(S / "ablations_report")],
    ["select_ablation.py"],
]:
    subprocess.run([python, str(S / command[0]), *command[1:]], check=True)
subprocess.run([python, str(S / "batch_full.py")], check=True)
