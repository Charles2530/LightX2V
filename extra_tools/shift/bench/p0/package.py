"""Archive this study and its clips without checkpoints or model caches."""

import csv
import os
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

root = Path(os.environ["R"])
base = Path(__file__).parent


def pack(name, files):
    with ZipFile(root / name, "w", compression=ZIP_DEFLATED, compresslevel=2) as z:
        for path, arc in files:
            z.write(path, arc)
    with ZipFile(root / name) as z:
        assert z.testzip() is None
        assert len(z.namelist()) == len(set(z.namelist())) == len(files)
    print(name, len(files), (root / name).stat().st_size)


files = [(p, p.name) for pattern in ("H3*.md", "*.csv", "*.json", "*.jsonl", "*.mp4", "*.jpg") for p in root.glob(pattern)]
files += [(p, "bench/p0/" + p.name) for p in base.iterdir() if p.is_file()]
files += [(p, "budget/" + p.name) for pattern in ("*.csv", "*.json", "*.npz") for p in (root / "budget").glob(pattern)]
files += [(Path("DynaShift/dynashift/projective.py"), "dynashift/projective.py")]
pack("H3-p0.zip", files)
with (root / "samples.csv").open() as f:
    clips = sorted({r["mp4"] for r in csv.DictReader(f)})
pack("H3-p0-clips.zip", [(root / "samples.csv", "samples.csv")] + [(root.parent / p, p) for p in clips])
