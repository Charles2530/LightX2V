"""Fixed inputs, regions and serialization for dense-oracle confirmation."""

import csv
import json
from pathlib import Path

import numpy as np

ROOT = Path("/mnt/afs_1/charles/codes/5090/LightX2V-main")
WORK = Path(__file__).resolve().parent
SOURCE = Path("/mnt/afs_1/charles/experiments/context_saturation_20261130")
SCENES = ["T04_TEXT", "I02_FACE", "F01_CLAP"]
ROI = {
    "T04_TEXT": ("sign", [0.27, 0.025, 0.68, 0.50]),
    "I02_FACE": ("mouth", [0.425, 0.51, 0.54, 0.66]),
    "F01_CLAP": ("hands", [0.35, 0.13, 0.65, 0.72]),
}


def write(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def csv_rows(path, rows):
    if not rows:
        return
    fields = list(dict.fromkeys(k for row in rows for k in row))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


def region_masks(scene, shape):
    _t, h, w = shape
    yy, xx = np.meshgrid((np.arange(h) + 0.5) / h, (np.arange(w) + 0.5) / w, indexing="ij")
    name, (x1, y1, x2, y2) = ROI[scene]
    local = (xx >= x1) & (xx < x2) & (yy >= y1) & (yy < y2)
    background = (xx < 0.24) | (xx >= 0.8)
    return {
        "all": np.ones(np.prod(shape), dtype=bool),
        name: np.broadcast_to(local, shape).reshape(-1).copy(),
        "background": np.broadcast_to(background, shape).reshape(-1).copy(),
    }


def quadrants(s, v, extreme=False):
    qlo, qhi = (0.25, 0.75) if extreme else (0.5, 0.5)
    sh, sl = s >= np.quantile(s, qhi), s < np.quantile(s, qlo)
    vh, vl = v >= np.quantile(v, qhi), v < np.quantile(v, qlo)
    return {
        "S_high_V_low": sh & vl,
        "S_low_V_high": sl & vh,
        "S_high_V_high": sh & vh,
        "S_low_V_low": sl & vl,
    }
