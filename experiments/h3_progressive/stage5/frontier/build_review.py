"""Anonymous E-best versus HHH, reusing the existing review page and schema."""

import csv
import importlib.util
import json
import re
import secrets
import shutil
import subprocess
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORK = HERE.parents[1]
spec = importlib.util.spec_from_file_location("review4", WORK / "stage4/build_review.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
selection = json.loads((HERE / "selection.json").read_text())
name = selection["selected_for_full"][0]
folder = HERE / "review"
folder.mkdir(exist_ok=True)
if (folder / "index.html").exists():
    raise FileExistsError("Preserve the existing review order")
review_id = secrets.token_hex(8)
pairs = []
keys = []
for source in sorted((HERE / "full" / name).glob("*/seed_*/video.mp4")):
    other = WORK / "stage3/full/HHH" / source.relative_to(HERE / "full" / name)
    assert other.exists()
    pair_id = secrets.token_hex(6)
    group = folder / "videos" / pair_id
    group.mkdir(parents=True)
    order = [("candidate", source), ("reference", other)]
    secrets.SystemRandom().shuffle(order)
    for label, (role, path) in zip(["A", "B"], order):
        shutil.copyfile(path, group / f"{label}.mp4")
        keys.append(
            {
                "review_id": review_id,
                "pair_id": pair_id,
                "label": label,
                "role": role,
                "candidate": name,
                "reference": "HHH",
                "id": source.parents[1].name,
                "seed": int(source.parent.name[5:]),
                "source": str(path),
            }
        )
    pairs.append({"pair_id": pair_id, "a": f"videos/{pair_id}/A.mp4", "b": f"videos/{pair_id}/B.mp4"})
assert len(pairs) == 48
markup = module.TEMPLATE.replace("__TITLE__", "03").replace("__DATA__", json.dumps({"review_id": review_id, "pairs": pairs}))
markup = markup.replace("原请求前后边界资源检查通过", "资源检查见独立实验记录")
for marker, key in [("__QUALITY__", "quality"), ("__AUDIO__", "audio"), ("__SYNC__", "sync")]:
    markup = markup.replace(
        marker, "".join(f'<label class="choice"><input type="radio" name="{key}" value="{value}">{value} · {label}</label>' for value, label in [("G", "B 更好"), ("S", "接近"), ("B", "B 更差")])
    )
(folder / "index.html").write_text(markup)
(folder / "review_identity.json").write_text(json.dumps({"review_id": review_id, "n_pairs": 48, "anonymous": True, "gsb_filled": False}, indent=2) + "\n")
keydir = HERE / "review_keys"
keydir.mkdir(exist_ok=True)
with (keydir / "blind_key.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(keys[0]))
    writer.writeheader()
    writer.writerows(keys)
script = re.search(r"<script>(.*?)</script>", markup, re.S).group(1)
check = folder / "syntax.js"
check.write_text(script)
subprocess.run(["node", "--check", str(check)], check=True)
check.unlink()
assert all(x not in markup for x in ["HHH", name, "T01_P1", "candidate", "reference"])
print("REVIEW_CREATED", 48, "anonymous pairs; human scores 0")
