"""One follow-up threshold, selected after low trigger rate in initial screen."""

import json
import subprocess
import time

from run_h3_consistent_study import environment
from run_h3_frontier_study import BASE_CONFIG, EXP, INPUTS, PYTHON, ROOT, read

while not (EXP / "followup_done.json").exists():
    time.sleep(10)
name = "rule90_95_t04"
out = EXP / "runs" / name
assert not out.exists(), f"Preserve existing result: {out}"
cfg = read(BASE_CONFIG)
cfg["research_frontier_router"] = {"mode": "rule", "threshold": 0.4}
p = EXP / "configs" / f"{name}.json"
p.write_text(json.dumps(cfg, indent=2) + "\n")
env = environment()
env["MASTER_PORT"] = "29617"
cmd = [
    PYTHON,
    "-u",
    str(ROOT / "run_h3_inference_ablation.py"),
    "--config",
    str(p),
    "--label",
    name,
    "--output-dir",
    str(out),
    "--repeats",
    "1",
    "--seed",
    "42",
    "--prompt-file",
    str(INPUTS / "prompt.txt"),
    "--first-frame",
    str(INPUTS / "first_frame.png"),
    "--last-frame",
    str(INPUTS / "last_frame.png"),
]
print("BEGIN " + name, flush=True)
with (EXP / f"{name}.log").open("w") as log:
    r = subprocess.run(cmd, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
m = read(out / "metrics.json", {})
row = {
    "name": name,
    "status": m.get("status", "failed_before_metrics"),
    "exit_code": r.returncode,
    "reason": "0.15 threshold triggered only 2/200 calls; post-hoc threshold screen on same input, not held-out validation",
}
(EXP / "threshold_followup.json").write_text(json.dumps(row, indent=2) + "\n")
print(json.dumps(row), flush=True)
assert r.returncode == 0
