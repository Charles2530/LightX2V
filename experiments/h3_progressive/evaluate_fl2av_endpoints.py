import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

root = Path(__file__).parent
inputs = Path("/mnt/afs_1/charles/experiments/minimax_h3/consistent_20261022/MiniMax_H3_consistent_inputs_20261022/inputs")
result = []
for name in ["HHHH", "LHHH075", "LLHH050"]:
    video = root / "FL2AV" / name / "measured_0.mp4"
    subprocess.run(["ffmpeg", "-v", "error", "-i", str(video), "-f", "null", "-"], check=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    cap = cv2.VideoCapture(str(video))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    frames = []
    for index in [0, count - 1]:
        cap.set(cv2.CAP_PROP_POS_FRAMES, index)
        ok, image = cap.read()
        if not ok:
            raise RuntimeError((video, index))
        frames.append(image)
    cap.release()
    row = {"variant": name, "frames": count, "full_av_decode_pass": True}
    for label, image in zip(["first", "last"], frames):
        target = cv2.imread(str(inputs / f"{label}_frame.png"))
        target = cv2.resize(target, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LANCZOS4)
        mse = np.mean((image.astype(np.float64) - target.astype(np.float64)) ** 2)
        row[label + "_psnr_db"] = float(10 * np.log10(255**2 / max(mse, 1e-12)))
    result.append(row)
    print(row, flush=True)
(root / "fl2av_endpoint_metrics.json").write_text(json.dumps(result, indent=2) + "\n")
