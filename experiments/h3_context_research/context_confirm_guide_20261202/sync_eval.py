"""Reuse the existing reference SyncNet/S3FD CPU evaluator; new outputs only."""

import argparse
import concurrent.futures
import importlib.util
import json
import os
import sys
import time
import traceback

import cv2
import torch
from common import ROOT, WORK, csv_rows, write

ORIGINAL = ROOT / "experiments/h3_progressive/freeze_criteria_20261130/sync_eval.py"
REFERENCE = ORIGINAL.parent / "syncnet/syncnet_python-master"
sys.path.insert(0, str(REFERENCE))
spec = importlib.util.spec_from_file_location("h3_reference_sync", ORIGINAL)
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def initialize():
    global DETECTOR, MODEL
    torch.set_num_threads(4)
    torch.set_grad_enabled(False)
    cv2.setNumThreads(1)
    os.chdir(REFERENCE)
    DETECTOR = module.S3FD(device="cpu")
    MODEL = module.S(num_layers_in_fc_layers=1024)
    MODEL.load_state_dict(torch.load(REFERENCE / "data/syncnet_v2.model", map_location="cpu", weights_only=True))
    MODEL.eval()


def task(path):
    dest = path.parent / "sync.json"
    try:
        module.evaluate(path.parent / "video.mp4", DETECTOR, MODEL)
    except (AssertionError, RuntimeError, ValueError, OSError, cv2.error) as error:
        write(
            dest,
            {
                "status": "failed",
                "error": str(error),
                "traceback": traceback.format_exc(),
                "sync_c": None,
                "sync_d": None,
            },
        )
        print("SYNC_FAILED", path.parent.name, str(error), flush=True)
    return path.parent.name


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    a = parser.parse_args()
    with concurrent.futures.ProcessPoolExecutor(max_workers=4, initializer=initialize) as pool:
        while True:
            paths = [p for p in (WORK / "jobs/I02_FACE_seed0").glob("*/decode.json") if json.loads((p.parent / "job.json").read_text())["phase"] in ["baseline", "replay", "online"]]
            ready = [p for p in paths if not (p.parent / "sync.json").exists()]
            for name in pool.map(task, ready):
                print("SYNC_SAVED", name, flush=True)
            if not a.watch:
                break
            time.sleep(20)
    rows = [
        {
            "scene": "I02_FACE_seed0",
            "tag": p.parent.name,
            **json.loads((p.parent / "sync.json").read_text()),
        }
        for p in paths
    ]
    write(WORK / "sync_results.json", rows)
    csv_rows(WORK / "sync_results.csv", rows)
    print("SYNC_COMPLETE", len(rows), flush=True)


if __name__ == "__main__":
    main()
