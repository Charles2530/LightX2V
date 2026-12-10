"""Run CPU evaluation only after this experiment's complete GPU queue."""

import json
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PYTHON = ROOT / ".venv_h3_runtime/bin/python"


def main():
    deadline = time.monotonic() + 10800
    while not (HERE / "gpu_queue_complete.json").exists():
        if time.monotonic() > deadline:
            raise TimeoutError("GPU queue not complete")
        time.sleep(5)
    commands = [
        [str(PYTHON), str(HERE / "evaluate.py"), "--source", str(HERE / "B_screen"), "--output", str(HERE / "B_eval"), "--workers", "4"],
        [str(PYTHON), str(HERE / "media_check.py"), "--source", str(HERE)],
        [str(PYTHON), str(HERE / "analyze.py")],
        [str(PYTHON), str(HERE / "report.py")],
    ]
    for command in commands:
        subprocess.run(command, cwd=ROOT, check=True)
    (HERE / "cpu_queue_complete.json").write_text(json.dumps(dict(complete=True)) + "\n")


if __name__ == "__main__":
    main()
