"""Decode user-completed B-vs-A G/S/B forms without assuming which side is candidate."""

import argparse
import csv
import json
from pathlib import Path

S = Path(__file__).parent


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--review-root", type=Path, default=S / "blind_review")
    p.add_argument("--keys", type=Path, default=S / "blind_keys")
    args = p.parse_args()
    results = {}
    columns = ["画质 G/S/B", "音频 G/S/B", "同步 G/S/B"]
    for folder in args.review_root.iterdir():
        if not folder.is_dir():
            continue
        form = folder / "gsb_form.csv"
        key = args.keys / (folder.name + "_blind_key.csv")
        if not form.exists() or not key.exists():
            continue
        with key.open() as stream:
            identity = {(row["pair_id"], row["label"]): row["role"] for row in csv.DictReader(stream)}
        values = {c: [] for c in columns}
        invalid = []
        with form.open() as stream:
            for row in csv.DictReader(stream):
                for column in columns:
                    judgment = row[column].strip().upper()
                    if judgment == "":
                        continue
                    if judgment not in ["G", "S", "B"]:
                        invalid.append({"pair_id": row["pair_id"], "column": column, "value": judgment})
                        continue
                    candidate_is_B = identity[(row["pair_id"], "B")] == "candidate"
                    normalized = judgment if candidate_is_B or judgment == "S" else {"G": "B", "B": "G"}[judgment]
                    values[column].append(normalized)
        results[folder.name] = {
            "metrics": {
                column: {
                    "n_filled": len(v),
                    "good": v.count("G"),
                    "same": v.count("S"),
                    "bad": v.count("B"),
                    "candidate_bad_rate": v.count("B") / len(v) if v else None,
                    "passes_bad_rate_threshold": v.count("B") / len(v) <= 0.3 if len(v) == 48 else None,
                }
                for column, v in values.items()
            },
            "invalid": invalid,
            "all_48_filled_all_dimensions": all(len(v) == 48 for v in values.values()),
        }
    (S / "gsb_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n")
    print("GSB filled comparisons", sum(r["all_48_filled_all_dimensions"] for r in results.values()), "of", len(results))


if __name__ == "__main__":
    main()
