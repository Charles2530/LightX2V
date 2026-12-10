"""Verify all 48 baseline artifacts and their frozen input identity."""

import hashlib
import json
import subprocess
from pathlib import Path

import torch

WORK = Path(__file__).parents[1]
ROOT = WORK.parents[1]
manifest = json.loads((WORK / "eval_set.json").read_text())
assert hashlib.sha256((WORK / "eval_set.json").read_bytes()).hexdigest() == (WORK / "stage1/eval_set_sha256.txt").read_text().strip()
result = []
for item in manifest["prompts"]:
    for seed in manifest["seeds"]:
        folder = WORK / "stage1/baseline" / item["id"] / f"seed_{seed}"
        data = json.loads((folder / "metrics.json").read_text())
        assert len(data["steps"]) == 4
        latent = torch.load(folder / "latents.pt", map_location="cpu", weights_only=True)
        assert torch.isfinite(latent["video"]).all() and torch.isfinite(latent["audio"]).all()
        assert len(latent["audio_trajectory"]) == 5
        media = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,nb_frames,width,height,duration", "-of", "json", str(folder / "video.mp4")]))
        video = next(s for s in media["streams"] if s["codec_type"] == "video")
        assert int(video["nb_frames"]) == item["num_frames"]
        assert (video["height"], video["width"]) == tuple(item["size"])
        assert any(s["codec_type"] == "audio" for s in media["streams"])
        subprocess.run(["ffmpeg", "-v", "error", "-i", str(folder / "video.mp4"), "-f", "null", "-"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
        result.append(
            {"id": item["id"], "seed": seed, "finite_latents": True, "full_av_decode": True, "frames": int(video["nb_frames"]), "boundary_checks_pass": data["resource"]["boundary_checks_pass"]}
        )
(WORK / "stage1/artifact_validation.json").write_text(json.dumps({"eval_manifest_unchanged": True, "samples": result, "n": len(result)}, indent=2) + "\n")
print("Validated", len(result), "HHHH samples; no quality conclusion implied")
