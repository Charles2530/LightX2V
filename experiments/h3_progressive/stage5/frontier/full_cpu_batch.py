"""Evaluate disjoint full-set prompt shards with the unchanged CPU metrics."""

import json
import os
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[3]
WORK = ROOT / "experiments/h3_progressive"
PYTHON = "/mnt/afs_1/charles/envs/vbench/bin/python"


def main():
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="", OMP_NUM_THREADS="4", OPENBLAS_NUM_THREADS="4")
    variants = json.loads((HERE / "selection.json").read_text())["selected_for_full"]
    records = []
    for variant in variants:
        sources = []
        prompts = sorted(path for path in (HERE / "full" / variant).iterdir() if path.is_dir())
        for index in range(4):
            shard = HERE / "full_cpu_inputs" / variant / f"part{index}"
            shard.mkdir(parents=True, exist_ok=True)
            for prompt in prompts[index::4]:
                link = shard / prompt.name
                if not link.exists():
                    link.symlink_to(prompt.resolve(), target_is_directory=True)
            sources.append(shard)
        target = HERE / "full_eval" / variant
        for mode in ["quality", "flow"]:
            processes = []
            try:
                for index, source in enumerate(sources):
                    if mode == "quality":
                        command = [PYTHON, str(WORK / "eval/metrics.py"), "--baseline", str(WORK / "stage1/baseline"), "--candidate", str(source), "--output", str(target / "quality")]
                    else:
                        command = [PYTHON, str(WORK / "eval/flow_warp.py"), "--baseline", str(source), "--output", str(target / "flow"), "--device", "cpu"]
                    log = (HERE / f"full_{variant}_{mode}_part{index}.log").open("w")
                    processes.append((subprocess.Popen(command, env=env, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT), log))
                    records.append({"mode": mode, "part": index, "command": command, "prompt_ids": [p.name for p in prompts[index::4]]})
                for process, _ in processes:
                    if process.wait(timeout=3500):
                        raise RuntimeError(f"CPU {mode} failed; preserve shard logs")
            finally:
                for process, log in processes:
                    if process.poll() is None:
                        process.terminate()
                        process.wait(timeout=20)
                    log.close()
            print("FULL_CPU_COMPLETE", variant, mode, flush=True)
    subprocess.run([PYTHON, str(HERE / "anti.py"), "--source", str(HERE / "full"), "--output", str(HERE / "full_anti"), "--workers", "4"], env=env, cwd=ROOT, check=True, timeout=3500)
    (HERE / "full_cpu_record.json").write_text(
        json.dumps({"complete": True, "workers": 4, "scope": "Disjoint prompt shards, shared per-sample result tree; unchanged evaluator, resumes existing complete JSON", "jobs": records}, indent=2)
        + "\n"
    )


if __name__ == "__main__":
    main()
