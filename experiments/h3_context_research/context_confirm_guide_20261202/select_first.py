"""Calibration-only first-stage selection. Hold test data until final parameters frozen."""

import csv
import json

from common import WORK, write

rows = list(csv.DictReader((WORK / "calibration_coverage.csv").open()))
point = 1
candidates = [r for r in rows if r["k"] == "1" and int(r["point"]) == point and r["method"] not in ["A0", "A1", "A3", "A5"]]
best = max(candidates, key=lambda r: float(r["coverage"]))
# Avoid selecting a complex predictor with zero deployment coverage.
if float(best["coverage"]) == 0:
    best = next(r for r in candidates if r["method"] == "A2_adaptive")
thresholds = json.loads((WORK / "thresholds.json").read_text())
tolerances = json.loads((WORK / "tolerances.json").read_text())["values"]
p = {
    "first_method": best["method"],
    "first_calibration_coverage": float(best["coverage"]),
    "point": point,
    "thresholds": thresholds,
    "tolerances": tolerances,
    "guide_beta": 0.0,
    "guide_layers": [24, 25],
    "enable_extra_verify": True,
    "selection_source": "train/cal only; no test metrics read",
    "guide_candidates": {"betas": [0.25, 0.75], "layer_groups": {"early": [0, 1], "middle": [24, 25], "late": [48, 49]}},
}
write(WORK / "pilot_parameters.json", p)
print("FIRST_SELECTED", p["first_method"], p["first_calibration_coverage"])
