from pathlib import Path

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import TwoSlopeNorm
from matplotlib.font_manager import FontProperties

WORK = Path(__file__).resolve().parent
OUT = WORK / "assets"
font = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams.update({"font.family": font.get_name(), "font.size": 10, "axes.unicode_minus": False, "svg.fonttype": "none"})
ids = ["T04_TEXT", "I02_FACE", "F01_CLAP"]
data = {id_: np.load(WORK / "analysis" / f"{id_}_context_gain.npz") for id_ in ids}
for source, title in [("audio", "音频输入固定为纯噪声"), ("reference", "移除参考图／关键帧")]:
    chosen = ids if source == "audio" else ids[1:]
    limit = float(np.quantile(np.concatenate([abs(data[i][source]).ravel() for i in chosen]), 0.99))
    limit = max(limit, 1e-8)
    fig, axs = plt.subplots(1, len(chosen), figsize=(4 * len(chosen), 2.9), layout="constrained", squeeze=False)
    for ax, id_ in zip(axs[0], chosen):
        d = data[id_]
        arr = d[source]
        t = arr.shape[0] // 2
        im = ax.imshow(arr[t], cmap="RdBu_r", norm=TwoSlopeNorm(vmin=-limit, vcenter=0, vmax=limit), interpolation="nearest")
        ax.set_title(id_)
        ax.set_xticks([])
        ax.set_yticks([])
    fig.colorbar(im, ax=list(axs[0]), fraction=0.025, pad=0.02, extend="both", label="G = V干预 − V正常（共享色标）")
    fig.suptitle(title)
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT / f"gain_{source}.{ext}", dpi=200)
    print(source, "limit", limit)
for source, title in [("spatial", "同帧 3×3 环邻居干预"), ("temporal", "前后 latent 帧同位置干预")]:
    fig, axs = plt.subplots(1, 3, figsize=(12, 3), layout="constrained", sharey=True)
    for ax, id_ in zip(axs, ids):
        d = data[id_]
        values = d[source].ravel()[d["probe_indices"]]
        reg = d["probe_regions"]
        order = np.argsort(reg, kind="stable")
        values = values[order]
        reg = reg[order]
        cols = {"background": "#56B4E9", "text": "#E69F00", "face": "#009E73", "mouth": "#CC79A7", "hands": "#0072B2"}
        ax.bar(np.arange(16), values, color=[cols[r] for r in reg], width=0.8)
        ax.axhline(0, color="black", lw=0.7)
        ax.set_title(id_)
        ax.set_xticks(np.arange(16), [r[:2] + str(j + 1) for j, r in enumerate(reg)], rotation=70, fontsize=7)
    axs[0].set_ylabel("探针 G（归一化方差增量）")
    from matplotlib.patches import Patch

    fig.legend(
        handles=[Patch(color=c, label=n) for n, c in [("背景", "#56B4E9"), ("文字", "#E69F00"), ("脸", "#009E73"), ("嘴", "#CC79A7"), ("手", "#0072B2")]],
        loc="outside upper center",
        ncol=5,
        frameon=False,
    )
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT / f"gain_{source}.{ext}", dpi=200)
