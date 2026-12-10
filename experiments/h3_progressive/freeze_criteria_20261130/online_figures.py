"""Full-length regional videos, sixteen-frame contact grids and policy curves."""

import json
import subprocess
from pathlib import Path

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from evaluate import ROIS
from matplotlib.font_manager import FontProperties

WORK = Path(__file__).resolve().parent
OUT = WORK / "assets"
OUT.mkdir(exist_ok=True)
FONT_PATH = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
plt.rcParams.update({"font.family": FontProperties(fname=FONT_PATH).get_name(), "font.size": 10, "axes.unicode_minus": False, "svg.fonttype": "none"})
COLORS = {"A": "#0072B2", "B": "#E69F00", "C": "#009E73", "D": "#CC79A7"}


def contacts(scene, budget):
    sources = [("dense", WORK / "online" / scene / "dense_seed0/video.mp4")]
    sources += [(s, WORK / "online" / scene / f"{s}_{budget}_seed0/video.mp4") for s in COLORS]
    if not all(path.exists() and (path.parent / "timing.json").exists() for _, path in sources):
        return
    roi_name, roi = ROIS[scene]
    width = 144
    height = 100
    left = 110
    top = 35
    font = ImageFont.truetype(FONT_PATH, 15)
    image = Image.new("RGB", (left + 16 * width, top + 5 * (height + 22)), "white")
    draw = ImageDraw.Draw(image)
    draws = []
    for row, (name, path) in enumerate(sources):
        cap = cv2.VideoCapture(str(path))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        indices = np.minimum(((np.arange(16) + 0.5) * count / 16).astype(int), count - 1)
        draw.text((5, top + row * (height + 22) + 35), name, font=font, fill="black")
        for col, index in enumerate(indices):
            cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
            ok, frame = cap.read()
            assert ok
            h, w = frame.shape[:2]
            x1, y1, x2, y2 = [int(value * scale) for value, scale in zip(roi, [w, h, w, h])]
            cropped = cv2.cvtColor(frame[y1:y2, x1:x2], cv2.COLOR_BGR2RGB)
            img = Image.fromarray(cropped)
            img.thumbnail((width - 2, height))
            x, y = left + col * width, top + row * (height + 22)
            image.paste(img, (x, y))
            draw.text((x, y + height), f"{index + 1}", font=font, fill="black")
        cap.release()
        draws.append({"strategy": name, "frames": indices.tolist(), "roi_pixels": [x1, y1, x2, y2]})
    draw.text((5, 4), f"{scene} / {roi_name} / 冻结目标{budget}% / seed0 / 完整时长等距16帧", font=font, fill="black")
    image.save(OUT / f"{scene}_{budget}_16frame_grid.png")
    (OUT / f"{scene}_{budget}_16frame_grid.json").write_text(json.dumps(draws, indent=2) + "\n")
    # A full-duration four-row local video supplements the requested frame grid.
    target = OUT / f"{scene}_{budget}_local_video_grid.mp4"
    if not target.exists():
        x1, y1, x2, y2 = draws[0]["roi_pixels"]
        command = ["ffmpeg", "-v", "error", "-y"]
        for _, path in sources[1:]:
            command += ["-i", str(path)]
        filters = []
        for i, (name, _) in enumerate(sources[1:]):
            filters.append(
                f"[{i}:v]crop={x2 - x1}:{y2 - y1}:{x1}:{y1},scale=672:192:force_original_aspect_ratio=decrease,pad=672:192:(ow-iw)/2:(oh-ih)/2,drawtext=fontfile={FONT_PATH}:text={name}:x=8:y=8:fontsize=25:fontcolor=white:box=1:boxcolor=black@0.6[v{i}]"
            )
        filters.append("[v0][v1][v2][v3]vstack=inputs=4[out]")
        command += [
            "-filter_complex_threads",
            "1",
            "-filter_complex",
            ";".join(filters),
            "-map",
            "[out]",
            "-map",
            "0:a:0",
            "-c:v",
            "libx264",
            "-preset",
            "ultrafast",
            "-crf",
            "20",
            "-threads",
            "2",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            str(target),
        ]
        subprocess.run(command, check=True)


def main():
    result = json.loads((WORK / "results.json").read_text())
    rows = result["rows"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.2), layout="constrained")
    for ax, scene in zip(axes, ["T04_TEXT", "I02_FACE", "F01_CLAP"]):
        dense = next((r for r in rows if r["scene"] == scene and r["strategy"] == "dense"), None)
        for method, color in COLORS.items():
            selected = sorted([r for r in rows if r["scene"] == scene and r["strategy"] == method], key=lambda r: r["frozen_ratio"])
            if not dense or not selected:
                continue
            x = [0] + [r["frozen_ratio"] * 100 for r in selected]
            y = [dense["musiq_full"]] + [r["musiq_full"] for r in selected]
            ax.plot(x, y, "-o", color=color, label=method, ms=4)
        if dense:
            spread = result["dense_seed_std"][scene]["musiq_full"]
            ax.axhspan(dense["musiq_full"] - spread, dense["musiq_full"] + spread, color="gray", alpha=0.12, label="dense ± 1σ")
        ax.set_title(scene)
        ax.set_xlabel("第4次前向前累计冻结（%）")
        ax.grid(alpha=0.2)
    axes[0].set_ylabel("全图 MUSIQ")
    fig.legend(*axes[0].get_legend_handles_labels(), loc="outside upper center", ncol=5, frameon=False)
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT / f"freeze_vs_musiq.{ext}", dpi=200)
    plt.close(fig)
    fig, axes = plt.subplots(2, 3, figsize=(12, 5.6), layout="constrained", sharey=True)
    for row, budget in enumerate([30, 50]):
        for ax, scene in zip(axes[row], ["T04_TEXT", "I02_FACE", "F01_CLAP"]):
            for method, color in COLORS.items():
                path = WORK / "online" / scene / f"{method}_{budget}_seed0/timing.json"
                if not path.exists():
                    continue
                timing = json.loads(path.read_text())
                ax.plot([1, 2, 3, 4], [r["frozen_after"] * 100 for r in timing["curve"]], "-o", color=color, label=method, ms=4)
            ax.set_title(f"{scene} / 目标{budget}%")
            ax.set_xticks([1, 2, 3, 4])
            ax.grid(alpha=0.2)
    axes[0, 0].set_ylabel("累计冻结（%）")
    axes[1, 0].set_ylabel("累计冻结（%）")
    for ax in axes[1]:
        ax.set_xlabel("主轨迹前向次数")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="outside upper center", ncol=4, frameon=False)
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT / f"freeze_curves.{ext}", dpi=200)
    for scene in ["T04_TEXT", "I02_FACE", "F01_CLAP"]:
        for budget in [30, 50]:
            contacts(scene, budget)


if __name__ == "__main__":
    main()
