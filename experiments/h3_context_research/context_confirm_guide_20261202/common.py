"""Frozen prompt splits, common serialization and decision-visible geometry."""

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path("/mnt/afs_1/charles/codes/5090/LightX2V-main")
WORK = Path(__file__).resolve().parent
OLD = Path("/mnt/afs_1/charles/experiments/context_saturation_20261130")
PRIOR = Path("/mnt/afs_1/charles/experiments/context_vs_history_20261202/final")
SPLITS = {"train": ["T01_P1", "I02_FACE", "F01_CLAP", "I04_BAKERY"], "calibration": ["T03_FACE", "I01_P5", "F02_RAMEN", "F03_BAKERY"], "test": ["T04_TEXT", "I03_ANIMAL", "I05_SHIP", "F04_SHIP"]}
ITEMS = {x["id"]: x for x in json.loads((ROOT / "experiments/h3_progressive/eval_set.json").read_text())["prompts"]}
SEEDS = [0, 1]
SIGMAS = [1.0, 0.9473684430122375, 0.8571428656578064, 0.6666666865348816]
ROI = {
    "T04_TEXT": ("sign", [0.27, 0.025, 0.68, 0.50]),
    "I02_FACE": ("mouth", [0.425, 0.51, 0.54, 0.66]),
    "F01_CLAP": ("hands", [0.35, 0.13, 0.65, 0.72]),
    "T03_FACE": ("mouth", [0.35, 0.40, 0.65, 0.72]),
    "I03_ANIMAL": ("subject", [0.2, 0.2, 0.8, 0.8]),
    "I05_SHIP": ("ship", [0.2, 0.2, 0.8, 0.8]),
    "F04_SHIP": ("ship", [0.2, 0.2, 0.8, 0.8]),
}


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def csv_rows(path, rows):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as f:
        wr = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        wr.writeheader()
        wr.writerows(rows)


def request(scene, seed):
    x = ITEMS[scene]
    r = {k: x[k] for k in ["task", "prompt", "size", "num_frames"]}
    r["seed"] = seed
    r.update({k: str(ROOT / v["path"]) for k, v in x["inputs"].items()})
    return r


def split_of(scene):
    return next(k for k, v in SPLITS.items() if scene in v)


def region_masks(scene, shape):
    t, h, w = shape
    yy, xx = np.meshgrid((np.arange(h) + 0.5) / h, (np.arange(w) + 0.5) / w, indexing="ij")
    edge = (xx < 0.24) | (xx >= 0.80)
    name, (x1, y1, x2, y2) = ROI.get(scene, ("subject", [0.25, 0.2, 0.75, 0.8]))
    local = (xx >= x1) & (xx < x2) & (yy >= y1) & (yy < y2)
    return {"all": np.ones(t * h * w, bool), "background": np.broadcast_to(edge, shape).reshape(-1).copy(), name: np.broadcast_to(local, shape).reshape(-1).copy()}


# Quality jobs use prompt+seed keys; ROI stays fixed before test evaluation.
SCENES = [s + f"_seed{seed}" for ids in SPLITS.values() for s in ids for seed in SEEDS]
for _ids in SPLITS.values():
    for _scene in _ids:
        ROI.setdefault(_scene, ("subject", [0.25, 0.2, 0.75, 0.8]))
        for _seed in SEEDS:
            ROI[_scene + f"_seed{_seed}"] = ROI[_scene]
