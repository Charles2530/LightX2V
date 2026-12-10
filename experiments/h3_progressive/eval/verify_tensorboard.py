"""Parse real traces with the TensorBoard plugin; briefly verify local HTTP UI."""

import json
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "experiments/h3_progressive"
sys.path.insert(0, str(ROOT / "runtime/h3_eval/tb_plugin"))
from torch_tb_profiler.profiler.data import RunProfileData

entry = WORK / "stage2/tensorboard_entry"
entry.mkdir(exist_ok=True)
paths = [("sp1_low", WORK / "stage2/sp1_clean/rank_0"), ("sp1_high", WORK / "stage2/sp1_selected/clean/step_2_high/rank_0")]
rows = []
for name, directory in paths:
    trace = next(directory.glob("*.pt.trace.json.gz"))
    folder = entry / name
    folder.mkdir(exist_ok=True)
    link = folder / trace.name
    if not link.exists():
        link.symlink_to(trace.resolve())
    cache = WORK / "stage2/tb_validation" / name
    cache.mkdir(parents=True, exist_ok=True)
    profile = RunProfileData.parse(name, "1", str(trace.resolve()), str(cache.resolve()))
    if not profile.has_kernel:
        raise ValueError(f"No GPU kernel data in {trace}")
    rows.append({"name": name, "trace": str(trace), "plugin_has_kernel": profile.has_kernel, "operators": len(profile.op_list_groupby_name)})
env = os.environ.copy()
env["PYTHONPATH"] = str(ROOT / "runtime/h3_eval/tensorboard")
log = (WORK / "stage2/tensorboard_server.log").open("w")
process = subprocess.Popen(
    [str(ROOT / ".venv_h3_runtime/bin/python"), "-m", "tensorboard.main", "--logdir", str(entry), "--host", "127.0.0.1", "--port", "16066", "--load_fast", "false"],
    stdout=log,
    stderr=subprocess.STDOUT,
    env=env,
    start_new_session=True,
)
http = None
try:
    deadline = time.monotonic() + 50
    while time.monotonic() < deadline:
        if process.poll() is not None:
            raise RuntimeError("TensorBoard exited; inspect server log")
        try:
            with urllib.request.urlopen("http://127.0.0.1:16066/", timeout=3) as response:
                http = {"status": response.status, "bytes": len(response.read())}
            with urllib.request.urlopen("http://127.0.0.1:16066/data/plugin/pytorch_profiler/runs", timeout=3) as response:
                runs = json.loads(response.read())
            if runs.get("runs"):
                http["profiler_runs"] = runs["runs"]
                break
            time.sleep(0.5)
        except OSError:
            time.sleep(0.5)
    if http is None or not http.get("profiler_runs"):
        raise RuntimeError("TensorBoard UI did not become available within 50 seconds")
finally:
    process.terminate()
    try:
        process.wait(timeout=10)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()
    log.close()
result = {
    "plugin": "torch-tb-profiler 0.4.3",
    "captures": rows,
    "local_http_check": http,
    "server_stopped": process.poll() is not None,
    "logdir": str(entry),
    "external_browser_verified": False,
    "command": f"PYTHONPATH={ROOT}/runtime/h3_eval/tensorboard {ROOT}/.venv_h3_runtime/bin/python -m tensorboard.main --logdir {entry} --host 127.0.0.1 --port 16066 --load_fast false",
}
(WORK / "stage2/tensorboard_verified.json").write_text(json.dumps(result, indent=2) + "\n")
print(json.dumps(result, indent=2))
