"""Reuse validated full-duration evaluator, deduplicating exact identical media only."""

import concurrent.futures
import hashlib
import json
import os
import shutil

from common import WORK, csv_rows, write
from evaluate import initialize, measure


def main():
    groups = {}
    for p in sorted((WORK / "jobs").glob("*/*/decode.json")):
        digest = hashlib.sha256((p.parent / "video.mp4").read_bytes()).hexdigest()
        # Selected-pixel statistics also depend on the exact replay mask.
        state = p.parent / "replay_state.pt"
        mask = hashlib.sha256(state.read_bytes()).hexdigest() if state.exists() else ""
        groups.setdefault((digest, mask), []).append(p)
    ready = [ps[0] for ps in groups.values() if not (ps[0].parent / "quality.json").exists()]
    with concurrent.futures.ProcessPoolExecutor(max_workers=int(os.environ.get("H3_QUALITY_WORKERS", "4")), initializer=initialize) as pool:
        for row in pool.map(measure, ready):
            print("QUALITY_DONE", row, flush=True)
    for ps in groups.values():
        source = ps[0].parent
        for p in ps[1:]:
            meta = json.loads((p.parent / "job.json").read_text())
            r = json.loads((source / "quality.json").read_text())
            r.update(meta)
            r["tag"] = p.parent.name
            r["identical_media_quality_source"] = str(source)
            write(p.parent / "quality.json", r)
            shutil.copy2(source / "quality_arrays.npz", p.parent / "quality_arrays.npz")
    rows = [json.loads(p.read_text()) for p in sorted((WORK / "jobs").glob("*/*/quality.json"))]
    csv_rows(WORK / "quality_all.csv", rows)
    write(WORK / "quality_all.json", rows)
    print("QUALITY_COMPLETE", len(rows), "unique", len(groups), flush=True)


if __name__ == "__main__":
    main()
