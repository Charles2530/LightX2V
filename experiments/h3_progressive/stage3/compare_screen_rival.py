"""Seven-case exploratory direct rivals, not a substitute for full-set inference."""

import importlib.util
import json
from pathlib import Path

S = Path(__file__).parent
spec = importlib.util.spec_from_file_location("paired", S.parent / "eval/paired_stats.py")
paired = importlib.util.module_from_spec(spec)
spec.loader.exec_module(paired)
rows = json.loads((S / "screen_report/per_sample.json").read_text())
facts = []
for candidate, opponent in [("LLHH050", "HHH"), ("LLLH050", "HH")]:
    a = [r for r in rows if r["variant"] == opponent]
    b = [r for r in rows if r["variant"] == candidate]
    for metric in ["subject_consistency", "background_consistency", "musiq", "aesthetic", "first_psnr_db", "last_psnr_db", "first_lpips_256x448", "last_lpips_256x448", "wall_s", "dit_s"]:
        sign = not any(x in metric for x in ["lpips", "wall_s", "dit_s"])
        facts.append({"candidate": candidate, "opponent": opponent, **paired.paired_summary(a, b, metric, sign)})
(S / "screen_report/direct_rivals.json").write_text(json.dumps(facts, indent=2) + "\n")
print("Exploratory direct rival metrics", len(facts))
