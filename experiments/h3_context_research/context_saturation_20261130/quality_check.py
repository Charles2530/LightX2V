"""CPU quality gate for complete stochastic continuation videos."""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path("/mnt/afs_1/charles/codes/5090/LightX2V-main")
WORK = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / "runtime/h3_eval/overlay"))
os.environ["TORCH_HOME"] = str(ROOT / "runtime/h3_eval/torch_cache")
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageDraw
from pyiqa.archs.musiq_arch import MUSIQ


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--id", default="I02_FACE")
    a = p.parse_args()
    torch.set_num_threads(8)
    cv2.setNumThreads(4)
    model = MUSIQ(pretrained_model_path="/mnt/afs_1/charles/models/vbench_cache/pyiqa_model/musiq_spaq_ckpt-358bb6af.pth").eval().requires_grad_(False)
    folder = WORK / a.id
    rows = []
    strips = []
    paths = [folder / "dense_control.mp4"] + sorted(folder.glob("*_k*_b0.mp4"))
    for path in paths:
        cap = cv2.VideoCapture(str(path))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        scores = []
        laps = []
        thumbs = []
        for index in ((np.arange(16) + 0.5) * n / 16).astype(int):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, img = cap.read()
            assert ok
            laps.append(float(cv2.Laplacian(cv2.cvtColor(img, cv2.COLOR_BGR2GRAY), cv2.CV_32F).var()))
            rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
            x = torch.from_numpy(rgb.copy()).permute(2, 0, 1)[None].float() / 255
            with torch.inference_mode():
                scores.append(float(model(F.interpolate(x, size=(293, 512), mode="bilinear", align_corners=False))))
            if len(thumbs) < 4 and len(scores) in [2, 6, 10, 14]:
                thumbs.append(Image.fromarray(rgb).resize((336, 192)))
        cap.release()
        row = dict(video=path.name, frames=n, musiq=float(np.mean(scores)), laplacian=float(np.mean(laps)))
        rows.append(row)
        print(row, flush=True)
        strip = Image.new("RGB", (4 * 336, 222), "white")
        d = ImageDraw.Draw(strip)
        d.text((8, 5), path.name + f"  MUSIQ {row['musiq']:.2f}", fill="black")
        for j, im in enumerate(thumbs):
            strip.paste(im, (336 * j, 30))
        strips.append(strip)
    if strips:
        im = Image.new("RGB", (1344, 222 * len(strips)), "white")
        for j, st in enumerate(strips):
            im.paste(st, (0, j * 222))
        im.save(folder / "quality_gate.png")
    (folder / "quality_gate.json").write_text(json.dumps(rows, indent=2) + "\n")


if __name__ == "__main__":
    main()
