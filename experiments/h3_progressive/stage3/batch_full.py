"""Run selected variants serially in bounded GPU batches; never parallel GPUs."""

import json
import os
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "experiments/h3_progressive"
S = WORK / "stage3"


def main():
    selection = json.loads((S / "selection.json").read_text())
    names = selection["selected_for_full"]
    env = os.environ.copy()
    env.update(CUDA_VISIBLE_DEVICES="0", MASTER_PORT="29744")
    for name in names:
        if len(list((S / "full" / name).glob("*/seed_*/metrics.json"))) == 48:
            continue
        log = S / f"full_{name}.log"
        command = [
            str(ROOT / "tools/h3_5090/run_progressive_guarded.py"),
            "--record",
            str(S / f"task_full_{name}.json"),
            "--devices",
            "GPU-a744b96f-a2a0-8a25-ca2d-4ee6774bc117",
            "--",
            str(ROOT / ".venv_h3_runtime/bin/python"),
            str(S / "run_experiment.py"),
            "--output",
            str(S / "full"),
            "--definitions",
            str(S / "full_variants.json"),
            "--definitions",
            str(S / "full_variants.json"),
            "--variants",
            name,
            "--seeds",
            "0",
            "1",
            "2",
        ]
        with log.open("a") as stream:
            subprocess.run([str(ROOT / ".venv_h3_runtime/bin/python"), *command], env=env, stdout=stream, stderr=subprocess.STDOUT, check=True)
        if len(list((S / "full" / name).glob("*/seed_*/metrics.json"))) != 48:
            raise RuntimeError("Incomplete full variant " + name)
        print("FULL_COMPLETE", name, flush=True)
    (S / "full_all_done.json").write_text(json.dumps({"variants": names, "samples_per_variant": 48}) + "\n")


if __name__ == "__main__":
    main()
