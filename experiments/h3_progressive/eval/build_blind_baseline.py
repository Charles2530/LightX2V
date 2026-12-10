"""One actual HHHH repeat pair now; full method comparisons await stage 3."""

import shutil
from pathlib import Path

WORK = Path(__file__).parents[1]
for label, source in [("baseline", "invariance_original"), ("repeat", "invariance_instrumented")]:
    dst = WORK / "stage1/review_sources" / label / "T01_P1/seed_0"
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(WORK / "stage1/baseline" / source / "video.mp4", dst / "video.mp4")
