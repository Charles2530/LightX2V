"""LPIPS on actual 16 decoded RGB samples, not MP4 differences or seed noise."""

import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
S = ROOT / "experiments/h3_progressive/stage4/vae"
sys.path.insert(0, str(ROOT / "runtime/h3_eval/overlay"))
os.environ["TORCH_HOME"] = str(ROOT / "runtime/h3_eval/torch_cache")
import lpips
import torch
import torch.nn.functional as F

torch.set_num_threads(8)
model = lpips.LPIPS(net="squeeze").eval().requires_grad_(False)
rows = []
with torch.inference_mode():
    for path in sorted(S.glob("*/*/metrics.json")):
        row = json.loads(path.read_text())
        variant = row["variant"]
        sample = torch.load(path.parent / "sample_rgb.pt", weights_only=True, map_location="cpu")
        ref = torch.load(S / "baseline" / row["id"] / "sample_rgb.pt", weights_only=True, map_location="cpu")
        a = F.interpolate(sample.permute(0, 3, 1, 2).float(), size=(256, 448), mode="bilinear", align_corners=False) / 127.5 - 1
        b = F.interpolate(ref.permute(0, 3, 1, 2).float(), size=(256, 448), mode="bilinear", align_corners=False) / 127.5 - 1
        val = float(model(a, b).mean())
        rows.append(
            {
                "variant": variant,
                "id": row["id"],
                "seed": 0,
                "n_frames": len(sample),
                "lpips_decoded_256x448": val,
                "psnr_uint8": row["psnr_uint8_vs_baseline"],
                "equal_uint8": row["equal_uint8_vs_baseline"],
            }
        )
(S / "decode_quality.json").write_text(json.dumps(rows, indent=2) + "\n")
print("VAE quality", len(rows), "replays")
