"""Evaluate completed candidate trees on CPU while GPU inference stays serial."""

import argparse
import json
import os
import subprocess
import time
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
ROOT = WORK.parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--variants", nargs="+", required=True)
    p.add_argument("--expected", type=int, required=True)
    p.add_argument("--wait-seconds", type=int, default=3400)
    args = p.parse_args()
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="8", OPENBLAS_NUM_THREADS="8")
    remaining = list(args.variants)
    deadline = time.monotonic() + args.wait_seconds
    while remaining and time.monotonic() < deadline:
        progress = False
        for variant in remaining[:]:
            source = args.source / variant
            target = args.output / variant
            files = list(source.glob("*/seed_*/metrics.json"))
            if len(files) < args.expected:
                continue
            target.mkdir(parents=True, exist_ok=True)
            jobs = [
                ("quality", [str(ROOT / "experiments/h3_progressive/eval/metrics.py"), "--baseline", str(WORK / "stage1/baseline"), "--candidate", str(source), "--output", str(target / "quality")]),
                ("flow", [str(ROOT / "experiments/h3_progressive/eval/flow_warp.py"), "--baseline", str(source), "--output", str(target / "flow"), "--device", "cpu"]),
            ]
            for label, command in jobs:
                count = len(list((target / label).glob("*/seed_*.json"))) if label == "quality" else len(list((target / label).glob("*/seed_*/flow.json")))
                if count >= args.expected:
                    continue
                with (target / f"{label}.log").open("a") as log:
                    subprocess.run(["/mnt/afs_1/charles/envs/vbench/bin/python", *command], env=env, stdout=log, stderr=subprocess.STDOUT, check=True, timeout=1700)
            (target / "done.json").write_text(json.dumps({"expected": args.expected, "exit": "complete"}) + "\n")
            remaining.remove(variant)
            progress = True
            print("EVAL_READY", variant, flush=True)
        if not progress:
            time.sleep(5)
    if remaining:
        raise TimeoutError("Candidates still pending: " + str(remaining))


if __name__ == "__main__":
    main()
