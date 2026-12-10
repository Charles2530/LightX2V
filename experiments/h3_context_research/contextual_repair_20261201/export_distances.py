"""Retain raw, normalized and log1p distances in all error tables."""

import json

import numpy as np
from common import SCENES, WORK, csv_rows, write


def main():
    denominator = {scene: float(np.load(WORK / "data" / scene / "k1.npz")["denominator"]) for scene in SCENES}
    tables = {
        "predictor_errors": [
            "squared_error_dense",
            "L2_dense",
            "squared_error_mean",
            "L2_mean",
        ],
        "head_metrics": [
            "corrected_error_mean",
            "direct_error_mean",
            "corrected_error_dense",
            "direct_error_dense",
        ],
        "replay_latent": ["latent_error", "latent_L2"],
        "head_replay_latent": ["latent_error", "latent_L2"],
        "replay_results": None,
    }
    for stem, keys in tables.items():
        path = WORK / f"{stem}.json"
        rows = json.loads(path.read_text())
        for row in rows:
            scene = row.get("scene", row.get("test"))
            d = denominator[scene]
            names = keys if keys is not None else [key for key in row if key.startswith("latent_error_") and not key.endswith(("_raw", "_log1p"))]
            for key in names:
                value = row[key]
                if value is None:
                    continue
                raw = value * (np.sqrt(d) if key.startswith("L2") or key == "latent_L2" else d)
                row[key + "_raw"] = float(raw)
                row[key + "_log1p"] = float(np.log1p(value))
                row[key + "_raw_log1p"] = float(np.log1p(raw))
        write(path, rows)
        csv_rows(WORK / f"{stem}.csv", rows)
    print("DISTANCE_EXPORT_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
