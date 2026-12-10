"""CPU evaluations after E generation, while F only replays decoder latents."""

import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
python = ROOT / ".venv_h3_runtime/bin/python"
deadline = time.monotonic() + 3500
while time.monotonic() < deadline:
    resource = HERE / "resources_screen.json"
    cleanup = HERE / "cleanup_screen.json"
    if resource.exists() and cleanup.exists():
        if not json.loads(resource.read_text()).get("resources_clear"):
            raise RuntimeError("E screen resources unverified")
        if json.loads(cleanup.read_text()).get("task_returncode") != 0:
            raise RuntimeError("E screen cleanup failed")
        break
    time.sleep(2)
else:
    raise TimeoutError("E screen not finished")
env = os.environ.copy()
env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
variants = list(json.loads((HERE / "variants.json").read_text()))
commands = [[str(python), str(HERE / "evaluate.py"), "--phase", "screen", "--variants", name] for name in variants]
# Quality/flow are independent across candidates. Anti jobs run after these
# evaluations separately to avoid two processes writing the same output tree.
# evaluate.py's optional --skip-anti leaves a single anti invocation below.
processes = []
try:
    for i, command in enumerate(commands):
        log = (HERE / f"screen_eval_part{i}.log").open("w")
        process = subprocess.Popen([*command, "--skip-anti"], env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        processes.append((process, log))
    for process, log in processes:
        code = process.wait(timeout=3500)
        log.close()
        if code:
            raise RuntimeError("CPU screen evaluation failed; original logs preserved")
finally:
    for process, log in processes:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=20)
        log.close()
subprocess.run(
    ["/mnt/afs_1/charles/envs/vbench/bin/python", str(HERE / "anti.py"), "--source", str(HERE / "screen"), "--output", str(HERE / "screen_anti"), "--workers", "8"],
    env=env,
    cwd=ROOT,
    check=True,
    timeout=3500,
)
subprocess.run([str(python), str(HERE / "analyze.py"), "--phase", "screen"], env=env, cwd=ROOT, check=True)
print("SCREEN_EVALUATION_COMPLETE", flush=True)
