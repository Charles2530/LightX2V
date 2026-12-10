"""Build per-variant complete original AV tables for Feishu, no path-only cells."""

import argparse
import json
from pathlib import Path

WORK = Path(__file__).resolve().parents[1]
S = WORK / "stage3"


def main():
    p = argparse.ArgumentParser()
    p.add_argument("variant")
    args = p.parse_args()
    root = S / "full" / args.variant
    manifest = json.loads((WORK / "eval_set.json").read_text())
    if len(list(root.glob("*/seed_*/metrics.json"))) != 48:
        raise RuntimeError("Wait for all 48 genuine samples")
    s = f"#### {args.variant} 全集原声视频\n\n- n=16 prompt×3 seed，单卡RTX5090，另一卡空闲；下方均为完整原声MP4。实际资源状态与成对CI见阶段3结果表，文件可读不代表质量通过。\n\n| Prompt／任务 | seed0 | seed1 | seed2 |\n|---|---|---|---|\n"
    for item in manifest["prompts"]:
        videos = []
        for seed in manifest["seeds"]:
            file = root / item["id"] / f"seed_{seed}" / "video.mp4"
            if not file.exists() or file.stat().st_size > 20 * 1024 * 1024:
                raise ValueError(("Missing or over Feishu media limit", file))
            videos.append(f"![{args.variant} {item['id']} seed{seed}]({file.relative_to(S)})")
        s += f"| {item['id']}／{item['task']} | " + " | ".join(videos) + " |\n"
    (S / f"feishu_full_videos_{args.variant}.md").write_text(s)
    print("Full AV table ready", args.variant)


if __name__ == "__main__":
    main()
