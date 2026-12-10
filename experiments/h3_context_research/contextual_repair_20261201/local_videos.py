"""Full-duration region comparisons and 16-frame grids; all are oracle replay."""

import subprocess

import cv2
import matplotlib.pyplot as plt
import numpy as np
from common import ROI, SCENES, WORK, write
from plot_results import save

METHODS = [
    "A_S_direct",
    "B_R_direct",
    "C_R_oracle",
    "D_R_context",
    "E_three_oracle",
    "H_R_head_v1",
    "H_R_head_v2",
]
LABELS = [
    "Dense",
    "S direct (future S)",
    "R direct (oracle R)",
    "R oracle mean",
    "R simple context",
    "Three-action oracle",
    "R + head v1",
    "R + head v2",
]


def main():
    outdir = WORK / "videos"
    outdir.mkdir(exist_ok=True)
    manifest = []
    for scene in SCENES:
        paths = [WORK / "jobs" / scene / tag / "video.mp4" for tag in ["dense"] + [f"replay_50_{method}" for method in METHODS]]
        assert all(p.exists() for p in paths)
        cap = [cv2.VideoCapture(str(path)) for path in paths]
        count = int(cap[0].get(cv2.CAP_PROP_FRAME_COUNT))
        samples = np.minimum(((np.arange(16) + 0.5) * count / 16).astype(int), count - 1)
        x1, y1, x2, y2 = ROI[scene][1]
        x1, y1, x2, y2 = int(1344 * x1), int(768 * y1), int(1344 * x2), int(768 * y2)
        target = outdir / f"{scene}_repair_comparison.mp4"
        cellw, cellh, title = 240, 144, 26
        cmd = [
            "ffmpeg",
            "-v",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{cellw * 4}x{(cellh + title) * 2}",
            "-r",
            "24",
            "-i",
            "pipe:0",
            "-i",
            str(paths[0]),
            "-map",
            "0:v:0",
            "-map",
            "1:a:0",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "20",
            "-threads",
            "2",
            "-c:a",
            "copy",
            str(target),
        ]
        process = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
        frames = [[] for _ in cap]
        for index in range(count):
            cells = []
            for row, video in enumerate(cap):
                ok, image = video.read()
                assert ok
                crop = image[y1:y2, x1:x2]
                if index in samples:
                    frames[row].append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
                scale = min(cellw / crop.shape[1], cellh / crop.shape[0])
                resized = cv2.resize(crop, (round(crop.shape[1] * scale), round(crop.shape[0] * scale)))
                canvas = np.zeros((cellh + title, cellw, 3), np.uint8)
                oy = title + (cellh - resized.shape[0]) // 2
                ox = (cellw - resized.shape[1]) // 2
                canvas[oy : oy + resized.shape[0], ox : ox + resized.shape[1]] = resized
                cv2.putText(
                    canvas,
                    LABELS[row],
                    (4, 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.4,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                cells.append(canvas)
            process.stdin.write(np.concatenate([np.concatenate(cells[:4], 1), np.concatenate(cells[4:], 1)], 0).tobytes())
        for video in cap:
            video.release()
        process.stdin.close()
        err = process.stderr.read().decode()
        assert process.wait() == 0, err
        fig, axes = plt.subplots(8, 16, figsize=(24, 11), layout="constrained")
        for row in range(8):
            for col in range(16):
                axes[row, col].imshow(frames[row][col], aspect="auto")
                axes[row, col].set_xticks([])
                axes[row, col].set_yticks([])
                if row == 0:
                    axes[row, col].set_title(f"f{samples[col]}", fontsize=8)
                if col == 0:
                    axes[row, col].set_ylabel(LABELS[row], fontsize=8)
        fig.suptitle(scene + " · 50% target · oracle replay · " + ROI[scene][0])
        save(fig, scene + "_local_grid")
        manifest.append(
            {
                "scene": scene,
                "video": str(target),
                "frames": count,
                "seed": 0,
                "classification": "oracle replay",
                "order": LABELS,
                "roi": [x1, y1, x2, y2],
                "sampled_frames": samples.tolist(),
            }
        )
    write(WORK / "local_video_manifest.json", manifest)
    print("LOCAL_VIDEOS_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
