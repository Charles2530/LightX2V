"""Render eight timestamps for all actually generated screen configurations."""

import importlib.util
import json
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
S = WORK / "stage3"
spec = importlib.util.spec_from_file_location("blind_materials", WORK / "eval/blind_materials.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
variants = json.loads((S / "variants.json").read_text())
roots = {"HHHH": WORK / "stage1/baseline"}
for name in variants:
    root = S / "screen" / name
    if len(list(root.glob("*/seed_0/video.mp4"))) == 7:
        roots[name] = root
# Avoid showing unpaired baseline-only extra prompts in the screen panel.
reference = S / "screen_baseline"
for root in list(roots.values())[1:]:
    for sample in root.glob("*/seed_0/video.mp4"):
        target = reference / sample.parent.parent.name / "seed_0"
        target.mkdir(parents=True, exist_ok=True)
        link = target / "video.mp4"
        source = WORK / "stage1/baseline" / sample.parent.parent.name / "seed_0/video.mp4"
        if not link.exists():
            link.symlink_to(source.resolve())
roots["HHHH"] = reference
module.contact_sheets(roots, S / "contact_sheets_screen")
print("Screen contacts", len(list((S / "contact_sheets_screen").glob("*.png"))), "configurations", len(roots))
