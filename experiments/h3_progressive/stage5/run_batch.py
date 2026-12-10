"""One bounded stage-five task with existing GPU observation and scope checks."""

import argparse
import json
import os
import signal
import subprocess
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
PYTHON = ROOT / ".venv_h3_runtime/bin/python"
DEVICES = ["GPU-a744b96f-a2a0-8a25-ca2d-4ee6774bc117", "GPU-9abc7d75-45fc-3dd8-5580-38d6688eacf8"]


def samples_written(path):
    # A concurrent capture flushes one JSON line at a time.
    return [json.loads(line) for line in path.read_text().splitlines(keepends=True) if line.endswith("\n")]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--visible", default="0")
    parser.add_argument("--port", default="29802")
    parser.add_argument("--devices", nargs="+", default=DEVICES, help="Exact monitored device UUIDs; default remains both experiment GPUs")
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    folder = args.folder.resolve()
    folder.mkdir(parents=True, exist_ok=True)
    task = folder / f"task_{args.label}.json"
    work = folder / f"workload_{args.label}.json"
    watch = folder / f"watch_{args.label}"
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    command = [str(x).replace("{TASK}", str(task)).replace("{WORK}", str(work)) for x in command]
    capture = subprocess.Popen([str(PYTHON), "tools/runtime/gpu_watch.py", "capture", "--devices", *args.devices, "--output", str(watch), "--seconds", "3500"], cwd=ROOT)
    task_process = None
    try:
        deadline = time.monotonic() + 30
        while time.monotonic() < deadline:
            samples = watch / "samples.jsonl"
            if samples.exists() and samples.stat().st_size:
                rows = samples_written(samples)
                if not rows:
                    time.sleep(0.25)
                    continue
                row = rows[-1]
                if row.get("error"):
                    raise RuntimeError(row["error"])
                assert all(not gpu["processes"] and gpu["memory_mib"] <= 256 and gpu["utilization_pct"] == 0 for gpu in row["gpus"]), row
                break
            if capture.poll() is not None:
                raise RuntimeError("capture exited before idle sample")
            time.sleep(0.25)
        else:
            raise TimeoutError("No idle sample")
        env = os.environ.copy()
        env.update(CUDA_VISIBLE_DEVICES=args.visible, MASTER_PORT=args.port)
        with (folder / f"{args.label}.log").open("w") as log:
            task_process = subprocess.Popen(
                [str(PYTHON), "tools/h3_5090/run_progressive_guarded.py", "--record", str(task), "--devices", *args.devices, "--", *command], env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT
            )
            while task_process.poll() is None:
                rows = samples_written(samples)
                info = json.loads(task.read_text()) if task.exists() else None
                for row in rows[-8:]:
                    if info and row["start"] >= info["start"]:
                        ended = work.exists() and row["start"] > json.loads(work.read_text())["end"]
                        if row.get("error") and not ended:
                            raise RuntimeError("GPU monitoring failed during task; timings rejected")
                        for gpu in row.get("gpus", []):
                            for process in gpu["processes"]:
                                if [info["pid"], info["start_ticks"]] not in process["ancestors"]:
                                    raise RuntimeError("Foreign GPU process; timings rejected")
                time.sleep(1)
        if task_process.returncode:
            raise RuntimeError(f"Task exited {task_process.returncode}; inspect original log")
        assert work.exists(), "Missing explicit workload scope"
        cutoff = time.monotonic() + 10
        while time.monotonic() < cutoff:
            rows = samples_written(samples)
            if any(row["start"] >= json.loads(work.read_text())["end"] and not row.get("error") for row in rows):
                break
            time.sleep(0.5)
    finally:
        try:
            if task_process is not None and task_process.poll() is None:
                # The guard catches interruption and terminates only its own session.
                task_process.send_signal(signal.SIGINT)
                task_process.wait(timeout=30)
        finally:
            if capture.poll() is None:
                capture.send_signal(signal.SIGTERM)
                capture.wait(timeout=10)
    with (folder / f"resources_{args.label}.json").open("w") as out:
        subprocess.run([str(PYTHON), "tools/runtime/gpu_watch.py", "check", "--samples", str(samples), "--task", str(work)], cwd=ROOT, stdout=out, check=True)
    import sys

    sys.path.insert(0, str(ROOT))
    from tools.runtime.gpu_watch import sample

    gpus = sample(args.devices, 2)
    assert all(not gpu["processes"] and gpu["memory_mib"] <= 256 for gpu in gpus)
    (folder / f"cleanup_{args.label}.json").write_text(json.dumps({"task_returncode": task_process.returncode, "task_process_exited": True, "gpus": gpus}, indent=2) + "\n")
    print("BATCH_COMPLETE", args.label, flush=True)


if __name__ == "__main__":
    main()
