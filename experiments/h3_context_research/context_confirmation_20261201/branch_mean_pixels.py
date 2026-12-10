"""Full-length decoded error to the matched branch-mean submission video."""

import json
from concurrent.futures import ProcessPoolExecutor

import cv2
import numpy as np
from common import ROI, WORK, csv_rows, write


def measure(folder):
    cv2.setNumThreads(1)
    meta = json.loads((folder / "job.json").read_text())
    ref = folder.with_name(f"commit_k{meta['k']}_{meta['selection']}_oracle_mean")
    x1, y1, x2, y2 = ROI[meta["scene"]][1]
    x1, y1, x2, y2 = int(x1 * 1344), int(y1 * 768), int(x2 * 1344), int(y2 * 768)
    totals = np.zeros(4)
    cap, reference = (
        cv2.VideoCapture(str(folder / "video.mp4")),
        cv2.VideoCapture(str(ref / "video.mp4")),
    )
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    for _ in range(count):
        ok, a = cap.read()
        rok, b = reference.read()
        assert ok and rok
        delta = (a.astype(np.float32) - b.astype(np.float32)) / 255
        local = delta[y1:y2, x1:x2]
        totals += [
            abs(delta).mean(),
            np.square(delta).mean(),
            abs(local).mean(),
            np.square(local).mean(),
        ]
    cap.release()
    reference.release()
    row = {
        "classification": "dense oracle analysis",
        "scene": meta["scene"],
        "k": meta["k"],
        "selection": meta["selection"],
        "predictor": meta["predictor"],
        "frames": count,
        "reference": "same-selection oracle-mean submission; unselected tokens equal dense final; RGB0..1",
        "pixel_L1_to_mean_full": float(totals[0] / count),
        "pixel_L2_to_mean_full": float(totals[1] / count),
        "pixel_L1_to_mean_local": float(totals[2] / count),
        "pixel_L2_to_mean_local": float(totals[3] / count),
    }
    write(folder / "branch_mean_pixel_error.json", row)
    return row


def main():
    folders = [p.parent for p in (WORK / "jobs").glob("*/*/job.json") if json.loads(p.read_text())["phase"] == "submission"]
    pending = [p for p in folders if not (p / "branch_mean_pixel_error.json").exists()]
    with ProcessPoolExecutor(max_workers=6) as pool:
        for row in pool.map(measure, pending):
            print(
                "MEAN_PIXEL_DONE",
                row["scene"],
                row["k"],
                row["selection"],
                row["predictor"],
                flush=True,
            )
    rows = [json.loads((p / "branch_mean_pixel_error.json").read_text()) for p in folders]
    write(WORK / "branch_mean_pixel_error.json", rows)
    csv_rows(WORK / "branch_mean_pixel_error.csv", rows)
    print("MEAN_PIXEL_COMPLETE", len(rows), flush=True)


if __name__ == "__main__":
    main()
