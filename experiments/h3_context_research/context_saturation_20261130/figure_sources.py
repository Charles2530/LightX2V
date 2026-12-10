import json
from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

WORK = Path(__file__).resolve().parent
OUT = WORK / "assets"
font = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams.update({"font.family": font.get_name(), "font.size": 10, "axes.unicode_minus": False, "svg.fonttype": "none"})
rows = json.loads((WORK / "analysis/sources.json").read_text())
names = ["self", "neighbors", "same_frame_other", "other_frames", "reference", "audio", "text"]
labels = ["自身", "同帧邻居", "同帧其余", "其他帧", "参考图", "音频", "文本"]
colors = ["#999999", "#56B4E9", "#0072B2", "#009E73", "#E69F00", "#CC79A7", "#6A51A3"]
fig, axs = plt.subplots(1, 3, figsize=(11, 3.1), layout="constrained")
for ax, id_, title in zip(axs, ["T04_TEXT", "I02_FACE", "F01_CLAP"], ["文字 T04", "人脸 I02", "拍手 F01"]):
    x = np.array([[next(r for r in rows if r["id"] == id_ and r["layer"] == "mean" and r["group"] == g)[n] * 100 for n in names] for g in ["early", "late"]])
    bottom = np.zeros(2)
    for j, (lab, col) in enumerate(zip(labels, colors)):
        ax.bar([0, 1], x[:, j], bottom=bottom, width=0.55, color=col, label=lab)
        bottom += x[:, j]
    ax.set_xticks([0, 1], ["早定型 <4", "晚定型 ≥4"])
    ax.set_title(title)
    ax.set_ylim(0, 100)
axs[0].set_ylabel("四层平均贡献占比（%）")
fig.legend(*axs[0].get_legend_handles_labels(), loc="outside upper center", ncol=7, frameon=False)
for ext in ["png", "pdf", "svg"]:
    fig.savefig(OUT / f"source_contributions_native.{ext}", dpi=200)
