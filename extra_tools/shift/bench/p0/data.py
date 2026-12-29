"""Existing paired artifacts, resolved by logical method and budget."""

import csv
import json
import os
from pathlib import Path

root = Path(os.environ["R"])
previous = Path(os.environ["PR"])
pure = Path(os.environ["PURE"])
ext = Path(os.environ["E"])
budgets = (4, 6, 8, 10, 12, 14)
methods = {n: ("A", "A2", "Last", "PhysLast", "W", "CAB") + (("SI", "DPM") if n in (8, 14) else ()) for n in budgets}
methods.update({29: ("A",), 200: ("Ref",)})


def read(path):
    with path.open() as f:
        return list(csv.DictReader(f))


def save(name, rows):
    with (root / name).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(dict.fromkeys(k for r in rows for k in r)))
        w.writeheader()
        w.writerows(rows)


def manifest(folder):
    return [r for i in (0, 1) for r in json.loads((folder / f"budget/manifest{i}.json").read_text())]


def metadata():
    lookup = {}
    for folder in (ext, previous, pure, root):
        for r in manifest(folder):
            if not 722001 <= r["seed"] <= 722016:
                continue
            k = r["seed"], r["nfe"], r["method"]
            assert k not in lookup
            lookup[k] = folder, r
    result = {}
    for n, ms in methods.items():
        for m in ms:
            for seed in range(722001, 722017):
                source = "Last" if n == 14 and m == "PhysLast" else m
                result[seed, n, m] = lookup[seed, n, source]
    assert len(result) == 672
    return result
