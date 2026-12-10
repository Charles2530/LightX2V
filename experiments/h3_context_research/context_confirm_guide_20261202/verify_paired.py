"""Paired controls: beta0 bitwise equality and confidence controls for oracle-perfect constant confidence."""

import json

import torch
from common import WORK, write


def main():
    torch.set_num_threads(4)
    rows = []
    for path in (WORK / "pilot").glob("*/*/paired.pt"):
        t = torch.load(path, weights_only=True)
        controls = json.loads((path.parent / "controls.json").read_text())
        count = 0
        for c in controls:
            if c["beta"] == 0:
                assert torch.equal(t[c["name"]], t["base"])
                count += 1
            if path.parent.name == "oracle_perfect" and c["mode"] == "B1":
                for control in ["B2", "B3"]:
                    assert torch.equal(t[c["name"]], t[c["name"][:-2] + control])
        rows.append(
            dict(path=str(path), beta0_checks=count, active=len(t["active_ids"]), retained_context=len(t["context_ids"]), controls=len(controls), empty_context_noop=len(t["context_ids"]) == 0)
        )
    write(WORK / "paired_verification.json", rows)
    print("PAIRED_VERIFIED", len(rows), flush=True)


if __name__ == "__main__":
    main()
"""/mnt/afs_1/charles/codes/5090/LightX2V-main/.venv_h3_runtime/bin/python /mnt/afs_1/charles/experiments/context_confirm_guide_20261202/verify_paired.py"""
