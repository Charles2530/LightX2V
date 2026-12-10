"""Resume existing CPU metrics over disjoint H3 prompt shards."""

import argparse
import json
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
WORK = HERE.parent
PYTHON = "/mnt/afs_1/charles/envs/vbench/bin/python"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
    a.output.mkdir(parents=True, exist_ok=True)
    prompts = sorted(p for v in a.source.iterdir() if v.is_dir() for p in v.iterdir() if p.is_dir() and list(p.glob("seed_*/metrics.json")))
    variants = sorted({prompt.parent.name for prompt in prompts})
    records = []
    for mode in ["quality", "flow"]:
        jobs = []
        try:
            for shard in range(a.workers):
                assignments = [prompt for prompt in prompts if variants.index(prompt.parent.name) % a.workers == shard]
                if not assignments:
                    continue
                task_file = a.output / f"{mode}_shard{shard}.json"
                commands = []
                for prompt in assignments:
                    variant = prompt.parent.name
                    source = a.output / "inputs" / variant / f"part{shard}"
                    source.mkdir(parents=True, exist_ok=True)
                    link = source / prompt.name
                    if not link.exists():
                        link.symlink_to(prompt.resolve(), target_is_directory=True)
                    if mode == "quality":
                        command = [PYTHON, str(WORK / "eval/metrics.py"), "--baseline", str(WORK / "stage1/baseline"), "--candidate", str(source), "--output", str(a.output / variant / "quality")]
                    else:
                        command = [PYTHON, str(WORK / "eval/flow_warp.py"), "--baseline", str(source), "--output", str(a.output / variant / "flow"), "--device", "cpu"]
                    if command not in commands:
                        commands.append(command)
                task_file.write_text(json.dumps(commands, indent=2) + "\n")
                worker = "import json,subprocess,sys; commands=json.load(open(sys.argv[1])); [subprocess.run(c,check=True) for c in commands]"
                log = (a.output / f"{mode}_shard{shard}.log").open("w")
                jobs.append((subprocess.Popen([PYTHON, "-c", worker, str(task_file)], cwd=ROOT, env=env, stdout=log, stderr=subprocess.STDOUT), log))
                records.append(dict(mode=mode, shard=shard, commands=commands))
            for process, _ in jobs:
                if process.wait() != 0:
                    raise RuntimeError(f"{mode} worker failed; inspect shard log")
        finally:
            for process, log in jobs:
                if process.poll() is None:
                    process.terminate()
                    process.wait(timeout=20)
                log.close()
        print("CPU_COMPLETE", mode, flush=True)
    subprocess.run([PYTHON, str(WORK / "stage5/frontier/anti.py"), "--source", str(a.source), "--output", str(a.output / "anti"), "--workers", str(a.workers)], cwd=ROOT, env=env, check=True)
    (a.output / "execution.json").write_text(json.dumps(dict(complete=True, jobs=records), indent=2) + "\n")


if __name__ == "__main__":
    main()
