"""Export full comparison facts to CSV for review and incremental iteration."""

import csv
import json
from pathlib import Path

S = Path(__file__).parent
for source, target in [("full_comparisons.json", "paired_results.csv"), ("category_comparisons.json", "category_results.csv")]:
    rows = json.loads((S / source).read_text())
    flat = []
    for row in rows:
        r = dict(row)
        if isinstance(r.get("ci95"), list):
            r["ci95_low"], r["ci95_high"] = r.pop("ci95")
        if isinstance(r.get("direction_adjusted_ci_sigma"), list):
            r["oriented_ci_sigma_low"], r["oriented_ci_sigma_high"] = r.pop("direction_adjusted_ci_sigma")
        flat.append({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v for k, v in r.items()})
    fields = sorted({key for r in flat for key in r})
    with (S / target).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(flat)
print("Paired/category CSV exports complete")
