"""Finish reports/review artifacts after bounded serial GPU batches complete."""

import json
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "experiments/h3_progressive"
S = WORK / "stage3"
python = str(ROOT / ".venv_h3_runtime/bin/python")
# This is a CPU-only orchestration wait. Every actual GPU batch has its own
# <=3500-second guard, task identity and cleanup; no global GPU deadline hidden.
while True:
    if (S / "full_all_done.json").exists() and (S / "full_metrics_done.json").exists():
        break
    time.sleep(5)
for command in [
    ["report.py", "--source", str(S / "full"), "--metrics", str(S / "full_eval"), "--output", str(S / "full_report")],
    ["compare_final.py"],
    ["export_long_tables.py"],
    ["audio_analysis.py", "--source", str(S / "full"), "--metrics", str(S / "full_eval"), "--output", str(S / "audio_full")],
    ["check_audio_replay.py"],
    ["validate_outputs.py", str(S / "full"), "--expected", str(48 * len(json.loads((S / "selection.json").read_text())["selected_for_full"]))],
    ["final_materials.py"],
    ["summarize_gsb.py"],
    ["audit_stage3.py", "--final"],
    ["update_status.py"],
]:
    subprocess.run([python, str(S / command[0]), *command[1:]], check=True)
print("Automatic artifacts complete; human GSB/missing semantic metrics still pending", flush=True)
