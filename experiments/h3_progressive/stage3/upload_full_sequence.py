"""Upload completed original-AV full tables serially using the existing CLI."""

import json
import os
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
S = ROOT / "experiments/h3_progressive/stage3"
DOCUMENT = "https://oi1te0vzc7x.feishu.cn/wiki/QKpXwQmPAiCj4vkmi7Rc7Kfhnzj"
variants = json.loads((S / "selection.json").read_text())["selected_for_full"]
env = os.environ.copy()
env.pop("ALL_PROXY", None)
env.pop("all_proxy", None)
for variant in variants:
    record = S / f"feishu_full_videos_{variant}.json"
    if variant == "LLHH050":
        deadline = time.monotonic() + 1800
        while record.exists() and not record.stat().st_size and time.monotonic() < deadline:
            time.sleep(5)
    if record.exists() and record.stat().st_size:
        if json.loads(record.read_text()).get("status") == "succeeded":
            continue
    deadline = time.monotonic() + 3500
    while time.monotonic() < deadline:
        task = S / f"task_full_{variant}.json"
        if task.exists() and json.loads(task.read_text()).get("returncode") == 0:
            break
        time.sleep(5)
    else:
        raise TimeoutError("Full variant not completed: " + variant)
    subprocess.run([str(ROOT / ".venv_h3_runtime/bin/python"), str(S / "publish_full_videos.py"), variant], check=True)
    for attempt in range(4):
        if attempt or record.exists():
            # Read the actual target before resuming any interrupted operation.
            # The CLI preserves idempotency tokens and uploads from its state.
            readback = S / f"feishu_full_videos_{variant}_readback_{attempt}.json"
            with readback.open("w") as stream:
                subprocess.run(["bash", str(Path.home() / "initial/tools/feishu.sh"), "read", "--document", DOCUMENT, "--blocks"], env=env, stdout=stream, check=True)
            snapshot = json.loads(readback.read_text())
            if "blocks" not in snapshot:
                raise RuntimeError("Cannot verify target before upload resume")
        with record.open("w") as out, (S / f"feishu_full_videos_{variant}.stderr.log").open("a") as err:
            result = subprocess.run(
                ["bash", str(Path.home() / "initial/tools/feishu.sh"), "upload", str(S / f"feishu_full_videos_{variant}.md"), "--base-dir", str(S), "--document", DOCUMENT],
                env=env,
                stdout=out,
                stderr=err,
            )
        if result.returncode == 0:
            break
        if attempt == 3:
            raise RuntimeError(f"Upload remains incomplete after readback/resume: {variant}")
        print("READBACK_BEFORE_RESUME", variant, attempt + 1, flush=True)
    print("FEISHU_FULL_AV", variant, flush=True)
(S / "full_videos_uploaded.json").write_text(json.dumps({"variants": variants, "videos_per_variant": 48}) + "\n")
