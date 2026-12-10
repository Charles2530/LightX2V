"""RAFT-small flow-compensated RGB error on the full clip at 4 fps.

Measured at 224x392 with 12 RAFT iterations. Occluded/out-of-bounds pixels are
excluded using forward/backward flow consistency; report mask coverage too.
"""

import argparse
import json
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from easydict import EasyDict
from vbench.third_party.RAFT.core.raft import RAFT

sys.path.insert(0, str(Path(__file__).parent))
from metrics import sample_video


def warp(image, flow):
    _, _, h, w = image.shape
    y, x = torch.meshgrid(torch.arange(h, device=image.device), torch.arange(w, device=image.device), indexing="ij")
    target = torch.stack((x, y), 0).float()[None] + flow
    grid = torch.stack((2 * target[:, 0] / (w - 1) - 1, 2 * target[:, 1] / (h - 1) - 1), -1)
    inside = (grid.abs() <= 1).all(-1, keepdim=True).permute(0, 3, 1, 2)
    return F.grid_sample(image, grid, mode="bilinear", padding_mode="zeros", align_corners=True), inside


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--device", default="cpu")
    args = p.parse_args()
    torch.set_num_threads(8)
    torch.set_num_interop_threads(2)
    checkpoint = Path("/mnt/afs_1/charles/models/vbench_cache/raft_model/models/raft-small.pth")
    model = RAFT(EasyDict(small=True, mixed_precision=False, alternate_corr=False, dropout=0))
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    model.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
    model.eval().requires_grad_(False).to(args.device)
    args.output.mkdir(parents=True, exist_ok=True)
    for path in sorted(args.baseline.glob("*/seed_*/video.mp4")):
        relative = path.relative_to(args.baseline)
        dst = args.output / relative.parent / "flow.json"
        dst.parent.mkdir(parents=True, exist_ok=True)
        if dst.exists():
            continue
        frames, indexes = sample_video(path, fps=4)
        images = torch.from_numpy(np.stack([cv2.resize(x, (392, 224), interpolation=cv2.INTER_AREA) for x in frames])).permute(0, 3, 1, 2).float().to(args.device)
        values = []
        cover = []
        with torch.inference_mode():
            for a, b in zip(images[:-1], images[1:]):
                a, b = a[None], b[None]
                _, flow = model(a, b, iters=12, test_mode=True)
                _, back = model(b, a, iters=12, test_mode=True)
                moved_back, inside = warp(back, flow)
                consistent = (flow + moved_back).square().sum(1, keepdim=True) < 0.01 * (flow.square().sum(1, keepdim=True) + moved_back.square().sum(1, keepdim=True)) + 0.5
                mask = inside & consistent
                moved, inside = warp(b / 255, flow)
                error = (a / 255 - moved).abs().mean(1, keepdim=True)
                if mask.any():
                    values.append(float(error[mask].mean()))
                cover.append(float(mask.float().mean()))
        result = {
            "id": relative.parts[0],
            "seed": int(relative.parts[1].split("_")[1]),
            "raft_warp_rgb_mae": float(np.mean(values)) if values else None,
            "valid_coverage": float(np.mean(cover)),
            "resolution": [224, 392],
            "sampling_fps": 4,
            "frame_indices": indexes,
            "model": "local RAFT-small",
            "iterations": 12,
            "note": "Lower error can also reward static content; not a quality or AV synchronization verdict.",
        }
        dst.write_text(json.dumps(result, indent=2) + "\n")
        print("FLOW", result["id"], result["seed"], result["raft_warp_rgb_mae"], flush=True)


if __name__ == "__main__":
    main()
