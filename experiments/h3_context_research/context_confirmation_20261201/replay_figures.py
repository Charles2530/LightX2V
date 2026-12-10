"""Oracle replay curves and full-duration local video comparisons."""

import json
import subprocess

import cv2
import matplotlib.pyplot as plt
import numpy as np
from common import ROI, SCENES, WORK, write
from figures import save

METHODS = ["A_S", "B_V", "C_R", "D_S_mean", "E_R_mean"]
LABELS = ["S-only (future S)", "V-only", "R-only", "S + oracle mean", "R + oracle mean"]
COLORS = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#D55E00"]


def local_comparison(scene):
    tags = ["dense"] + ["replay_50_" + m for m in METHODS]
    paths = [WORK / "jobs" / scene / tag / "video.mp4" for tag in tags]
    caps = [cv2.VideoCapture(str(p)) for p in paths]
    count = int(caps[0].get(cv2.CAP_PROP_FRAME_COUNT))
    indices = np.minimum(((np.arange(16) + 0.5) * count / 16).astype(int), count - 1)
    x1, y1, x2, y2 = ROI[scene][1]
    box = int(x1 * 1344), int(y1 * 768), int(x2 * 1344), int(y2 * 768)
    x1, y1, x2, y2 = box
    cellw, cellh = 240, 144
    titleh = 26
    out = WORK / "assets" / f"{scene}_replay50_local.mp4"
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
        f"{cellw * 3}x{(cellh + titleh) * 2}",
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
        str(out),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.PIPE)
    sampled = [[] for _ in tags]
    for frame in range(count):
        cells = []
        for row, cap in enumerate(caps):
            ok, image = cap.read()
            assert ok, (scene, row, frame)
            crop = image[y1:y2, x1:x2]
            if frame in indices:
                sampled[row].append(cv2.cvtColor(crop, cv2.COLOR_BGR2RGB))
            scale = min(cellw / crop.shape[1], cellh / crop.shape[0])
            resized = cv2.resize(crop, (round(crop.shape[1] * scale), round(crop.shape[0] * scale)))
            canvas = np.zeros((cellh + titleh, cellw, 3), np.uint8)
            oy = titleh + (cellh - resized.shape[0]) // 2
            ox = (cellw - resized.shape[1]) // 2
            canvas[oy : oy + resized.shape[0], ox : ox + resized.shape[1]] = resized
            label = "Dense" if row == 0 else LABELS[row - 1]
            cv2.putText(
                canvas,
                label,
                (5, 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.43,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cells.append(canvas)
        grid = np.concatenate(
            [np.concatenate(cells[:3], axis=1), np.concatenate(cells[3:], axis=1)],
            axis=0,
        )
        proc.stdin.write(grid.tobytes())
    for cap in caps:
        cap.release()
    proc.stdin.close()
    stderr = proc.stderr.read().decode()
    assert proc.wait() == 0, stderr
    fig, axes = plt.subplots(6, 16, figsize=(24, 8), layout="constrained")
    for row in range(6):
        for col in range(16):
            axes[row, col].imshow(sampled[row][col], aspect="auto")
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
            if row == 0:
                axes[row, col].set_title(f"f{indices[col]}", fontsize=9)
            if col == 0:
                axes[row, col].set_ylabel("Dense" if row == 0 else LABELS[row - 1], fontsize=9)
    fig.suptitle(f"{scene} · oracle replay · 50% target · {ROI[scene][0]}", fontsize=15)
    save(fig, f"{scene}_replay50_local")
    return {
        "scene": scene,
        "video": str(out.relative_to(WORK)),
        "frames": count,
        "fps": 24,
        "roi_pixels": list(box),
        "grid_order": ["dense"] + METHODS,
        "sampled_frames": indices.tolist(),
        "classification": "oracle replay",
    }


def main():
    quality = json.loads((WORK / "replay_quality.json").read_text())
    all_quality = json.loads((WORK / "quality_all.json").read_text())
    sigma = json.loads((WORK / "seed_sigma.json").read_text())["values"]
    for filename, key, ylabel in [
        (
            "replay_error",
            "latent_squared_error_all",
            "归一化 latent 平方损伤（越低越好）",
        ),
        ("replay_local_quality", "musiq_local", "局部 MUSIQ"),
        ("replay_laplacian", "laplacian_local", "局部 Laplacian 方差"),
    ]:
        fig, axes = plt.subplots(1, 3, figsize=(13, 4.2), layout="constrained")
        for scene, ax in zip(SCENES, axes):
            baseline = next(q for q in all_quality if q["scene"] == scene and q["tag"] == "dense")
            base = 0 if key == "latent_squared_error_all" else baseline[key]
            if key in sigma[scene]:
                ax.axhspan(
                    base - sigma[scene][key],
                    base + sigma[scene][key],
                    color="gray",
                    alpha=0.13,
                    label="dense ± seed σ",
                )
            for method, label, color in zip(METHODS, LABELS, COLORS):
                rows = sorted(
                    [q for q in quality if q["scene"] == scene and q["method"] == method],
                    key=lambda q: q["actual_fraction"],
                )
                ax.plot(
                    [0] + [100 * q["actual_fraction"] for q in rows],
                    [base] + [q[key] for q in rows],
                    "-o",
                    label=label,
                    color=color,
                    ms=4,
                )
            ax.set_title(scene + " · oracle replay")
            ax.set_xlabel("实际冻结比例（%）")
            ax.set_ylabel(ylabel)
            ax.grid(alpha=0.18)
        fig.legend(
            *axes[0].get_legend_handles_labels(),
            loc="outside lower center",
            ncol=3,
            frameon=False,
            fontsize=9,
        )
        save(fig, filename)
    results = [local_comparison(scene) for scene in SCENES]
    write(WORK / "local_video_manifest.json", results)
    print(
        "REPLAY_FIGURES_COMPLETE 3 curves, 3 contact sheets, 3 full-duration local videos",
        flush=True,
    )


if __name__ == "__main__":
    main()
