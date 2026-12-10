"""Validate real stage-3 artifacts without conflating validity and quality."""

import argparse
import hashlib
import json
import subprocess
from pathlib import Path

import torch

WORK = Path(__file__).resolve().parents[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("source", type=Path)
    p.add_argument("--expected", type=int)
    args = p.parse_args()
    assert hashlib.sha256((WORK / "eval_set.json").read_bytes()).hexdigest() == (WORK / "stage1/eval_set_sha256.txt").read_text().strip()
    manifest = json.loads((WORK / "eval_set.json").read_text())
    inputs = {x["id"]: x for x in manifest["prompts"]}
    rows = []
    for path in sorted(args.source.glob("*/*/seed_*/metrics.json")):
        t = json.loads(path.read_text())
        folder = path.parent
        item = inputs[t["id"]]
        latent = torch.load(folder / "latents.pt", weights_only=True, map_location="cpu")
        assert torch.isfinite(latent["video"]).all() and torch.isfinite(latent["audio"]).all()
        assert latent["audio_trajectory"].shape[0] == len(t["steps"]) + 1
        probe = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,width,height,nb_frames,duration", "-of", "json", str(folder / "video.mp4")]))
        video = next(x for x in probe["streams"] if x["codec_type"] == "video")
        assert int(video["nb_frames"]) == item["num_frames"]
        assert [video["height"], video["width"]] == item["size"]
        assert any(x["codec_type"] == "audio" for x in probe["streams"])
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(folder / "video.mp4"), "-f", "null", "-"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        rows.append(
            {
                "variant": t["variant"],
                "id": t["id"],
                "seed": t["seed"],
                "full_decode": True,
                "finite_latents": True,
                "audio_states": len(latent["audio_trajectory"]),
                "boundary_pass": t["resource"]["boundary_checks_pass"],
                "resource_timeout": t["resource"]["resource_query_timeout"],
            }
        )
    if args.expected is not None:
        assert len(rows) == args.expected, (len(rows), args.expected)
    (args.source / "artifact_validation.json").write_text(json.dumps({"samples": rows, "n": len(rows), "quality_pass_inferred": False}, indent=2) + "\n")
    print("VALIDATED", args.source, len(rows))


if __name__ == "__main__":
    main()
