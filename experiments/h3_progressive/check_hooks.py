"""Run required repository hooks while preserving pre-existing unrelated edits."""

import os
import subprocess
from pathlib import Path

paths = subprocess.check_output(["git", "-c", "safe.directory=" + str(Path.cwd()), "ls-files", "-z"]).split(b"\0")
owned = {"lightx2v/models/runners/minimax_h3/minimax_h3_runner.py"}
original = {os.fsdecode(p): Path(os.fsdecode(p)).read_bytes() for p in paths if p and Path(os.fsdecode(p)).is_file() and os.fsdecode(p) not in owned}
try:
    result = subprocess.run([".venv_h3_runtime/bin/pre-commit", "run", "--all-files"])
finally:
    restored = []
    for name, data in original.items():
        path = Path(name)
        if path.exists() and path.read_bytes() != data:
            path.write_bytes(data)
            restored.append(name)
    print("Preserved unrelated paths:", restored, flush=True)
raise SystemExit(result.returncode)
