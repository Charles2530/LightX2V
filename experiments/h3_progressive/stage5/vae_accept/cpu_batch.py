"""Bounded CPU metric shards; keep parent alive and record actual exit codes."""

import argparse
import json
import signal
import subprocess
from pathlib import Path

OUT = Path(__file__).resolve().parent
PYTHON = "/mnt/afs_1/charles/envs/vbench/bin/python"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--label", required=True)
    parser.add_argument("--first-shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=8)
    args = parser.parse_args()
    processes = []
    try:
        for shard in range(args.first_shard, args.shards):
            log = (OUT / f"{args.label}_{shard}.log").open("w")
            process = subprocess.Popen([PYTHON, str(OUT / "evaluate.py"), "--shard", str(shard), "--shards", str(args.shards), "--threads", "4"], stdout=log, stderr=subprocess.STDOUT)
            processes.append((shard, process, log))
        for shard, process, _ in processes:
            process.wait(timeout=3500)
    finally:
        for _, process, log in processes:
            if process.poll() is None:
                process.send_signal(signal.SIGTERM)
                process.wait(timeout=20)
            log.close()
        rows = [{"shard": shard, "pid": process.pid, "returncode": process.returncode} for shard, process, _ in processes]
        (OUT / f"{args.label}_exits.json").write_text(json.dumps(rows, indent=2) + "\n")
    assert all(row["returncode"] == 0 for row in rows), rows
    print("CPU_BATCH_COMPLETE", args.label, rows, flush=True)


if __name__ == "__main__":
    main()
