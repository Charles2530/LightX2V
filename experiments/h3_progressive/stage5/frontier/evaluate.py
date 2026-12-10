"""Bounded CPU evaluation using the existing quality, flow and anti-blur metrics."""

import argparse
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
WORK = ROOT / "experiments/h3_progressive"
HERE = Path(__file__).resolve().parent
PYTHON = "/mnt/afs_1/charles/envs/vbench/bin/python"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--phase", choices=["screen", "full"], required=True)
    p.add_argument("--variants", nargs="+", required=True)
    p.add_argument("--skip-anti", action="store_true")
    args = p.parse_args()
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
    for name in args.variants:
        source = HERE / args.phase / name
        target = HERE / (args.phase + "_eval") / name
        target.mkdir(parents=True, exist_ok=True)
        for label, command in [
            ("quality", [str(WORK / "eval/metrics.py"), "--baseline", str(WORK / "stage1/baseline"), "--candidate", str(source), "--output", str(target / "quality")]),
            ("flow", [str(WORK / "eval/flow_warp.py"), "--baseline", str(source), "--output", str(target / "flow"), "--device", "cpu"]),
        ]:
            with (target / f"{label}.log").open("a") as log:
                subprocess.run([PYTHON, *command], env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT, timeout=3500, check=True)
        print("EVALUATED", args.phase, name, flush=True)
    if args.skip_anti:
        return
    with (HERE / (args.phase + "_anti.log")).open("a") as log:
        subprocess.run(
            [PYTHON, str(HERE / "anti.py"), "--source", str(HERE / args.phase), "--output", str(HERE / (args.phase + "_anti")), "--workers", "4"],
            env=env,
            cwd=ROOT,
            stdout=log,
            stderr=subprocess.STDOUT,
            timeout=3500,
            check=True,
        )


if __name__ == "__main__":
    main()
