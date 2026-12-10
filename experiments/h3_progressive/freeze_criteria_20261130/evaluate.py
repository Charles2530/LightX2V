"""CPU MUSIQ and native Laplacian, with fixed full-duration regional comparisons."""

import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[3]
WORK = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "runtime/h3_eval/overlay"))
from pyiqa.archs.musiq_arch import MUSIQ

ROIS = {
    "T04_TEXT": ("sign", [0.27, 0.025, 0.68, 0.50]),
    "I02_FACE": ("mouth", [0.425, 0.51, 0.54, 0.66]),
    "F01_CLAP": ("hands", [0.35, 0.13, 0.65, 0.72]),
}


def evaluate(path, model):
    scene = path.parent.parent.name
    region, fractions = ROIS[scene]
    capture = cv2.VideoCapture(str(path))
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    samples = np.minimum(((np.arange(16) + 0.5) * count / 16).astype(int), count - 1)
    musiq = {"full": [], "local": []}
    lap = {"full": [], "local": []}
    lap_log = {"full": [], "local": []}
    actual_crop = None
    for frame_index in range(count):
        ok, image = capture.read()
        assert ok, (path, frame_index)
        h, w = image.shape[:2]
        x1, y1, x2, y2 = [int(value * scale) for value, scale in zip(fractions, [w, h, w, h])]
        actual_crop = [x1, y1, x2, y2]
        local = image[y1:y2, x1:x2]
        for key, img in [("full", image), ("local", local)]:
            gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
            raw = float(cv2.Laplacian(gray, cv2.CV_32F, ksize=1).var())
            lap[key].append(raw)
            lap_log[key].append(float(np.log1p(raw / 255**2)))
            if frame_index in samples:
                rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
                x = torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None].float() / 255
                if key == "full":
                    x = F.interpolate(x, size=(293, 512), mode="bilinear", align_corners=False)
                elif max(img.shape[:2]) > 512:
                    shape = tuple(round(d * 512 / max(img.shape[:2])) for d in img.shape[:2])
                    x = F.interpolate(x, size=shape, mode="bilinear", align_corners=False)
                musiq[key].append(float(model(x)))
    capture.release()
    result = {
        "scene": scene,
        "name": path.parent.name,
        "frames": count,
        "region": region,
        "roi_fraction": fractions,
        "roi_pixels": actual_crop,
        "quality_frame_indices": samples.tolist(),
        "musiq_full": float(np.mean(musiq["full"])),
        "musiq_local": float(np.mean(musiq["local"])),
        "laplacian_full": float(np.mean(lap["full"])),
        "laplacian_local": float(np.mean(lap["local"])),
        "laplacian_log_full": float(np.mean(lap_log["full"])),
        "laplacian_log_local": float(np.mean(lap_log["local"])),
        "spatial_method": "global MUSIQ resized 293x512; local MUSIQ native crop capped max-side512; Laplacian variance every native-resolution frame",
    }
    np.savez_compressed(path.parent / "quality_per_frame.npz", musiq_full=musiq["full"], musiq_local=musiq["local"], laplacian_full=lap["full"], laplacian_local=lap["local"])
    (path.parent / "quality.json").write_text(json.dumps(result, indent=2) + "\n")
    print("QUALITY_DONE", json.dumps(result), flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--watch", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(8)
    torch.set_num_interop_threads(2)
    torch.set_grad_enabled(False)
    cv2.setNumThreads(2)
    model = MUSIQ(pretrained_model_path="/mnt/afs_1/charles/models/vbench_cache/pyiqa_model/musiq_spaq_ckpt-358bb6af.pth").eval().requires_grad_(False)
    while True:
        timings = sorted((WORK / "online").glob("*/*/timing.json"))
        for timing in timings:
            if not (timing.parent / "quality.json").exists():
                evaluate(timing.parent / "video.mp4", model)
        if not args.watch or len(timings) >= 33:
            break
        time.sleep(20)


if __name__ == "__main__":
    main()
