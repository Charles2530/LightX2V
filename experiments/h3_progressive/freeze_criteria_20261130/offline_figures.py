"""Nine oracle-coloured quadrants, with consistent per-scene score axes."""

import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.font_manager import FontProperties
from scipy.stats import rankdata

WORK = Path(__file__).resolve().parent
OUT = WORK / "assets"
OUT.mkdir(exist_ok=True)
font = FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc")
plt.rcParams.update({"font.family": font.get_name(), "font.size": 10, "axes.unicode_minus": False, "svg.fonttype": "none"})
for scene, name in [("T04_TEXT", "文字"), ("I02_FACE", "人脸"), ("F01_CLAP", "拍手")]:
    summaries = json.loads((WORK / "offline" / f"{scene}.json").read_text())
    fig, axs = plt.subplots(1, 3, figsize=(12, 3.7), layout="constrained")
    for k, ax in zip([1, 2, 3], axs):
        d = np.load(WORK / "offline" / f"{scene}_k{k}.npz")
        x, y = d["d23"], d["V"]
        colour = rankdata(d["L"]) / len(x)
        order = np.argsort(colour, kind="stable")
        im = ax.scatter(x[order], y[order], c=colour[order], s=0.35, cmap="viridis", vmin=0, vmax=1, rasterized=True, linewidths=0)
        ax.set_xscale("symlog", linthresh=0.005)
        ax.set_yscale("symlog", linthresh=0.002)
        ax.axvline(np.quantile(x, 0.75), color="#D55E00", lw=1)
        ax.axhline(np.quantile(y, 0.25), color="#D55E00", lw=1)
        s = summaries[k - 1]["large_difference_low_variance"]
        ax.set_title(f"{name} · 第{k}步\n大差低V：{s['count']} token，高损伤 {s['high_loss_fraction']:.1%}")
        ax.set_xlabel("d23（归一化 latent L2，事后分数）")
        ax.set_ylabel("V（归一化方差）")
    fig.colorbar(im, ax=list(axs), fraction=0.025, pad=0.02, label="冻结损伤 L 在本场景／步的分位")
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT / f"{scene}_quadrants.{ext}", dpi=200)
    # Each requested scene-step also has its own standalone figure.
    for k in [1, 2, 3]:
        d = np.load(WORK / "offline" / f"{scene}_k{k}.npz")
        f, ax = plt.subplots(figsize=(5.2, 4.1), layout="constrained")
        im = ax.scatter(d["d23"], d["V"], c=rankdata(d["L"]) / len(d["L"]), s=0.6, cmap="viridis", vmin=0, vmax=1, rasterized=True, linewidths=0)
        ax.set_xscale("symlog", linthresh=0.005)
        ax.set_yscale("symlog", linthresh=0.002)
        ax.axvline(np.quantile(d["d23"], 0.75), color="#D55E00", lw=1)
        ax.axhline(np.quantile(d["V"], 0.25), color="#D55E00", lw=1)
        s = summaries[k - 1]["large_difference_low_variance"]
        ax.set_title(f"{name} · 第{k}步，大差低V高损伤 {s['high_loss_fraction']:.1%}")
        ax.set_xlabel("d23（归一化 latent L2，事后分数）")
        ax.set_ylabel("V（归一化方差）")
        f.colorbar(im, ax=ax, label="L 分位")
        for ext in ["png", "pdf", "svg"]:
            f.savefig(OUT / f"{scene}_k{k}_quadrant.{ext}", dpi=180)
        plt.close(f)
    plt.close(fig)
