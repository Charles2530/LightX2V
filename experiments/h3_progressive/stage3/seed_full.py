"""Reuse declared screen pairs in the full set, preserving provenance/selection bias."""

import json
from pathlib import Path

S = Path(__file__).parent.resolve()
selection = json.loads((S / "selection.json").read_text())
links = []
for name in selection["selected_for_full"]:
    source = S / "screen" / name
    for path in source.glob("*/seed_0/metrics.json"):
        target = S / "full" / name / path.parent.parent.name / "seed_0"
        target.parent.mkdir(parents=True, exist_ok=True)
        if not target.exists():
            target.symlink_to(path.parent.resolve(), target_is_directory=True)
        links.append({"variant": name, "target": str(target), "source": str(path.parent), "reuse": "exploratory screen case included in full set, not an independent new observation"})
(S / "full_screen_reuse.json").write_text(json.dumps(links, indent=2) + "\n")
print("Explicitly reused screen pairs", len(links))
