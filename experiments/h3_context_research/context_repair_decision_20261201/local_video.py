"""Full-duration local comparisons; no cropped duration or online-speed claims."""

import subprocess

import cv2
import numpy as np
from common import ROI, SCENES, WORK, write


def main():
    dest = WORK / "videos"
    dest.mkdir(exist_ok=True)
    rows = []
    for scene in SCENES:
        tags = [
            "local_k2_direct",
            "local_k2_oracle",
            "local_k2_best_analytic",
            "local_k2_ridge",
            "dense",
        ]
        labels = ["Direct", "Oracle mean", "Best analytic", "LOSO ridge", "Dense"]
        paths = [WORK / "jobs" / scene / tag / "video.mp4" for tag in tags]
        caps = [cv2.VideoCapture(str(p)) for p in paths]
        count = int(caps[0].get(cv2.CAP_PROP_FRAME_COUNT))
        x1, y1, x2, y2 = ROI[scene][1]
        box = [int(x1 * 1344), int(y1 * 768), int(x2 * 1344), int(y2 * 768)]
        x1, y1, x2, y2 = box
        w, h, th = 240, 160, 26
        out = dest / f"{scene}_k2_repair.mp4"
        process = subprocess.Popen(
            [
                "ffmpeg",
                "-v",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{w * 5}x{h + th}",
                "-r",
                "24",
                "-i",
                "pipe:0",
                "-i",
                str(paths[-1]),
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
                str(out),
            ],
            stdin=subprocess.PIPE,
            stderr=subprocess.PIPE,
        )
        for frame in range(count):
            cells = []
            for cap, label in zip(caps, labels):
                ok, image = cap.read()
                assert ok
                crop = image[y1:y2, x1:x2]
                scale = min(w / crop.shape[1], h / crop.shape[0])
                crop = cv2.resize(crop, (round(crop.shape[1] * scale), round(crop.shape[0] * scale)))
                canvas = np.zeros((h + th, w, 3), np.uint8)
                oy = th + (h - crop.shape[0]) // 2
                ox = (w - crop.shape[1]) // 2
                canvas[oy : oy + crop.shape[0], ox : ox + crop.shape[1]] = crop
                cv2.putText(
                    canvas,
                    label,
                    (6, 18),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.45,
                    (255, 255, 255),
                    1,
                    cv2.LINE_AA,
                )
                cells.append(canvas)
            process.stdin.write(np.concatenate(cells, axis=1).tobytes())
        for cap in caps:
            cap.release()
        process.stdin.close()
        error = process.stderr.read().decode()
        assert process.wait() == 0, error
        rows.append(
            {
                "scene": scene,
                "path": str(out),
                "frames": count,
                "classification": "dense oracle analysis",
                "labels": labels,
                "roi_pixels": box,
            }
        )
    write(WORK / "local_videos.json", rows)
    print("LOCAL_VIDEO_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
