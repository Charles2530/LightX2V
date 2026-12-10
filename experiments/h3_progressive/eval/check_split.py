"""Reject exact/normalized evaluation leakage in a proposed prompt split."""

import argparse
import hashlib
import json
import re
import unicodedata
from pathlib import Path


def normalize(prompt):
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", prompt).strip().casefold())


def check(eval_path, train_path):
    data = json.loads(Path(eval_path).read_text())
    target = {normalize(row["prompt"]): row["id"] for row in data["prompts"]}
    path = Path(train_path)
    if path.suffix == ".json":
        values = json.loads(path.read_text())
        values = values.get("prompts", values) if isinstance(values, dict) else values
        prompts = [x["prompt"] if isinstance(x, dict) else x for x in values]
    else:
        prompts = [x.strip() for x in path.read_text().splitlines() if x.strip()]
    overlaps = [{"train_index": i, "eval_id": target[normalize(p)]} for i, p in enumerate(prompts) if normalize(p) in target]
    result = {
        "train_count": len(prompts),
        "eval_count": len(target),
        "overlaps": overlaps,
        "normalization": "NFKC + casefold + whitespace",
        "semantic_overlap_checked": False,
        "eval_set_sha256": hashlib.sha256(Path(eval_path).read_bytes()).hexdigest(),
    }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("train_file")
    parser.add_argument("--eval-set", default=str(Path(__file__).parents[1] / "eval_set.json"))
    args = parser.parse_args()
    result = check(args.eval_set, args.train_file)
    print(json.dumps(result, ensure_ascii=False, indent=2))
    raise SystemExit(bool(result["overlaps"]))
