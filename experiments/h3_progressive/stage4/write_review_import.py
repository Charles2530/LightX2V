"""Validate and decode exported anonymous web scores without manufacturing GSB."""

import argparse
import csv
import json
from pathlib import Path

S = Path(__file__).parent
p = argparse.ArgumentParser()
p.add_argument("csv_file", type=Path)
p.add_argument("--priority", choices=["01", "02"], required=True)
args = p.parse_args()
identity = json.loads((S / "review" / ("priority_" + args.priority) / "review_identity.json").read_text())
with (S / "review_keys" / ("priority_" + args.priority + "_blind_key.csv")).open() as stream:
    keys = {(r["pair_id"], r["label"]): r for r in csv.DictReader(stream)}
with args.csv_file.open(encoding="utf-8-sig") as stream:
    rows = list(csv.DictReader(stream))
seen = set()
result = {k: [] for k in ["quality_GSB", "audio_GSB", "sync_GSB"]}
for row in rows:
    if row["review_id"] != identity["review_id"] or (row["pair_id"], "A") not in keys:
        raise ValueError("Review identity mismatch")
    if row["pair_id"] in seen:
        raise ValueError("Duplicate pair")
    seen.add(row["pair_id"])
    candidate_B = keys[(row["pair_id"], "B")]["role"] == "candidate"
    for col in result:
        value = row[col].strip().upper()
        if not value:
            continue
        if value not in ["G", "S", "B"]:
            raise ValueError((col, value))
        normalized = value if candidate_B or value == "S" else {"G": "B", "B": "G"}[value]
        result[col].append(normalized)
summary = {
    "review_id": identity["review_id"],
    "priority": args.priority,
    "rows_imported": len(rows),
    "human_input_file": str(args.csv_file),
    "metrics": {k: {"n": len(v), "candidate_bad": v.count("B"), "candidate_bad_rate": v.count("B") / len(v) if v else None, "all_48_filled": len(v) == 48} for k, v in result.items()},
}
(S / ("gsb_result_" + args.priority + ".json")).write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
