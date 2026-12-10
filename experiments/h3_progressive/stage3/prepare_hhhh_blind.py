"""Prepare genuine candidate-vs-HHHH review sets once full candidates exit."""

import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "experiments/h3_progressive"
S = WORK / "stage3"
names = [n for n in json.loads((S / "selection.json").read_text())["selected_for_full"] if n not in ["HHH", "HH"]]
for name in names:
    if json.loads((S / f"task_full_{name}.json").read_text()).get("returncode") != 0:
        raise RuntimeError("Candidate still running")
    output = S / "blind_review" / f"{name}_vs_HHHH"
    if output.exists():
        raise FileExistsError("Inspect existing/partial review tree before retry " + str(output))
    subprocess.run(
        [str(ROOT / ".venv_h3_runtime/bin/python"), str(WORK / "eval/blind_materials.py"), "--baseline", str(WORK / "stage1/baseline"), "--candidate", str(S / "full" / name), "--output", str(output)],
        check=True,
    )
    source = output.parent / "blind_keys" / (output.name + "_blind_key.csv")
    keys = S / "blind_keys"
    keys.mkdir(exist_ok=True)
    shutil.move(source, keys / source.name)
    print("REAL_HHHH_BLIND", name, flush=True)
