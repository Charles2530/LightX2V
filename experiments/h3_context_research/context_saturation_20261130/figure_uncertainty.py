"""Measured maps: one shared variance scale, and a separate shared pixel-difference scale."""

from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.font_manager import FontProperties

WORK = Path(__file__).resolve().parent
OUT = WORK / "assets"
OUT.mkdir(exist_ok=True)
font = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams.update({"font.family": font.get_name(), "font.size": 10, "axes.unicode_minus": False, "svg.fonttype": "none"})
ids = ["T04_TEXT", "I02_FACE", "F01_CLAP"]
ds = [np.load(WORK / "analysis" / f"{i}_uncertainty.npz") for i in ids]
vmax = float(np.quantile(np.concatenate([d[k].ravel() for d in ds for k in ["v1", "v2", "v3"]]), 0.99))
fig, axs = plt.subplots(3, 6, figsize=(18, 5.7), layout="constrained")
for row, (id_, data) in enumerate(zip(ids, ds)):
    image = np.load(WORK / id_ / "step_4.middle.npy")
    frame = [243, 192, 124][row] // 2
    spans = np.resize([1, 4, 4, 4, 4], data["v1"].shape[0])
    ti = int(np.searchsorted(np.cumsum(spans), frame, side="right"))
    axs[row, 0].imshow(image)
    axs[row, 0].set_ylabel(["文字 T04", "人脸 I02", "拍手 F01"][row])
    for c, key in enumerate(["v1", "v2", "v3", "d23", "d34"], 1):
        im = axs[row, c].imshow(data[key][ti], cmap="magma", vmin=0, vmax=vmax if c <= 3 else 16, interpolation="nearest")
        if c == 3:
            vimage = im
        if c == 5:
            dimage = im
    for ax in axs[row]:
        ax.set_xticks([])
        ax.set_yticks([])
for ax, title in zip(axs[0], ["最终帧", "V¹", "V²", "V³", "2→3 像素差", "3→4 像素差"]):
    ax.set_title(title)
fig.colorbar(vimage, ax=axs[:, 1:4], fraction=0.015, pad=0.015, extend="max", label="归一化方差（共享色标）")
fig.colorbar(dimage, ax=axs[:, 4:6], fraction=0.022, pad=0.015, extend="max", label="灰度差（0–255，16+ 截顶）")
for ext in ["png", "pdf", "svg"]:
    fig.savefig(OUT / f"uncertainty_3scenes.{ext}", dpi=200)
print("variance color maximum", vmax)
