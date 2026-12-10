"""Serial continuation of the current H3 batches after their recorded cleanup."""

import json
import subprocess
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
PYTHON = ROOT / ".venv_h3_runtime/bin/python"


def batch(label, sp, port, args):
    command = [str(PYTHON), "experiments/h3_progressive/stage5/run_batch.py", "--folder", str(HERE), "--label", label, "--visible", "0,1" if sp == 2 else "0", "--port", str(port), "--"]
    if sp == 2:
        command += [str(PYTHON), "-m", "torch.distributed.run", "--standalone", "--nproc_per_node=2"]
    else:
        command += [str(PYTHON)]
    command += ["experiments/h3_progressive/stage6/run.py", "--sp", str(sp), "--output", str(HERE / label), *args, "--launch-record", "{TASK}", "--workload-record", "{WORK}"]
    (HERE / f"{label}_command.json").write_text(json.dumps(command, indent=2) + "\n")
    with (HERE / f"{label}_batch.log").open("w") as log:
        result = subprocess.run(command, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
    if result.returncode:
        raise RuntimeError(f"{label} failed with {result.returncode}; retain original logs")


def main():
    # Wait only for this turn's known B_timing workload; never terminate another job.
    cleanup = HERE / "cleanup_B_timing.json"
    deadline = time.monotonic() + 3500
    while not cleanup.exists():
        if time.monotonic() > deadline:
            raise TimeoutError("B_timing cleanup record not available")
        time.sleep(5)
    record = json.loads(cleanup.read_text())
    resource = json.loads((HERE / "resources_B_timing.json").read_text())
    assert record["task_returncode"] == 0 and record["task_process_exited"] and resource["resources_clear"]
    variants = list(json.loads((HERE / "variants.json").read_text()))
    for variant in variants:
        source = HERE / "B_timing" / variant / "T01_P1" / "seed_0"
        assert (source / "metrics.json").exists()
        dest = HERE / "B_screen" / variant / "T01_P1"
        dest.mkdir(parents=True, exist_ok=True)
        link = dest / "seed_0"
        if not link.exists():
            link.symlink_to(source.resolve(), target_is_directory=True)
    batch("B_screen", 1, 29843, ["--variants", *variants, "--ids", "T03_FACE", "T04_TEXT", "I01_P5", "I02_FACE", "F01_CLAP", "F05_STATIC_FACE", "--p1-repeats", "1", "--warmup-p1-only"])
    batch("A_profile_sp2", 2, 29844, ["--window", "4", "--variants", "HHHH", "HHH", "HH", "--ids", "T01_P1", "--p1-repeats", "1", "--profile"])
    (HERE / "gpu_queue_complete.json").write_text(json.dumps(dict(complete=True, batches=["B_timing", "B_screen", "A_profile_sp2"])) + "\n")


if __name__ == "__main__":
    main()
