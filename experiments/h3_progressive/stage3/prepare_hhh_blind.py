"""Prepare slow-tier comparisons to genuine completed HHH inputs on CPU."""

import json
import shutil
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "experiments/h3_progressive"
S = WORK / "stage3"
assert json.loads((S / "task_full_HHH.json").read_text())["returncode"] == 0
for variant in [n for n in json.loads((S / "selection.json").read_text())["selected_for_full"] if n not in ["HHH", "HH"] and not n.startswith("LLLH")]:
    target = S / "blind_review" / f"{variant}_vs_HHH"
    if target.exists():
        raise FileExistsError("Inspect existing tree before retry: " + str(target))
    subprocess.run(
        [str(ROOT / ".venv_h3_runtime/bin/python"), str(WORK / "eval/blind_materials.py"), "--baseline", str(S / "full/HHH"), "--candidate", str(S / "full" / variant), "--output", str(target)],
        check=True,
    )
    keys = S / "blind_keys"
    keys.mkdir(exist_ok=True)
    source = target.parent / "blind_keys" / (target.name + "_blind_key.csv")
    shutil.move(source, keys / source.name)
    print("REAL_HHH_BLIND", variant, flush=True)
