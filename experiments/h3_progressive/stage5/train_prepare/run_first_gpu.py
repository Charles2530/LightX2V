"""Serial G probes after an explicit GPU handoff; no waiting or job submission."""

import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
HERE = Path(__file__).resolve().parent
PYTHON = ROOT / ".venv_h3_runtime/bin/python"


def batch(label, command, visible="0"):
    subprocess.run(
        [
            str(PYTHON),
            str(ROOT / "experiments/h3_progressive/stage5/run_batch.py"),
            "--folder",
            str(HERE),
            "--label",
            label,
            "--visible",
            visible,
            "--port",
            "29841",
            "--",
            *command,
            "--launch-record",
            "{TASK}",
            "--workload-record",
            "{WORK}",
        ],
        cwd=ROOT,
        check=True,
    )


def main():
    capture = str(HERE / "real_block_124.pt")
    log = []
    jobs = [
        ("projection_124", [str(PYTHON), str(HERE / "gpu_probe.py"), "--mode", "projection", "--input", capture, "--output", str(HERE / "projection_124.json")], "0"),
        ("block_124", [str(PYTHON), str(HERE / "gpu_probe.py"), "--mode", "block", "--input", capture, "--output", str(HERE / "block_124.json")], "0"),
        ("data_first", [str(PYTHON), str(HERE / "generate_data.py"), "--student", "HH_c", "--limit", "1", "--output", str(HERE / "data_HH_c")], "0"),
        (
            "fsdp64attn124",
            [
                str(PYTHON),
                "-m",
                "torch.distributed.run",
                "--standalone",
                "--nproc_per_node=2",
                str(HERE / "gpu_probe.py"),
                "--mode",
                "fsdp",
                "--input",
                capture,
                "--output",
                str(HERE / "fsdp64attn124.json"),
                "--rank",
                "64",
                "--attention-only",
                "--frames",
                "124",
                "--objective-data",
                str(HERE / "data_HH_c/sample_000.pt"),
            ],
            "0,1",
        ),
    ]
    for label, command, visible in jobs:
        try:
            batch(label, command, visible)
            status = "process_and_resources_complete"
        except subprocess.CalledProcessError as error:
            status = f"batch_failed_exit_{error.returncode}"
        log.append({"label": label, "status": status})
        (HERE / "first_gpu_sequence.json").write_text(json.dumps(log, indent=2) + "\n")
        # A failed diagnostic must be read before deciding a retry or proceeding.
        if status.startswith("batch_failed"):
            break


if __name__ == "__main__":
    main()
