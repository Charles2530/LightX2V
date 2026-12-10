"""Bounded experiment launcher with gpu_watch-compatible task identity."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path


def write_record(path, record):
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(record, indent=2) + "\n")
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--record", required=True)
    parser.add_argument("--devices", nargs="+", required=True)
    parser.add_argument("command", nargs=argparse.REMAINDER)
    args = parser.parse_args()
    command = args.command[1:] if args.command[:1] == ["--"] else args.command
    if not command:
        parser.error("a command is required")
    path = Path(args.record)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = Path(f"/proc/{os.getpid()}/stat").read_text().rsplit(")", 1)[1].split()
    record = {
        "pid": os.getpid(),
        "start_ticks": int(fields[19]),
        "boot_id": Path("/proc/sys/kernel/random/boot_id").read_text().strip(),
        "devices": args.devices,
        "start": time.monotonic(),
        "command": command,
    }
    write_record(path, record)
    process = subprocess.Popen(command, start_new_session=True)
    try:
        code = process.wait(timeout=3500)
    except BaseException:
        import signal

        os.killpg(process.pid, signal.SIGTERM)
        try:
            process.wait(timeout=20)
        except subprocess.TimeoutExpired:
            os.killpg(process.pid, signal.SIGKILL)
            process.wait()
        raise
    finally:
        record.update(end=time.monotonic(), returncode=process.returncode)
        write_record(path, record)
    sys.exit(code)


if __name__ == "__main__":
    main()
