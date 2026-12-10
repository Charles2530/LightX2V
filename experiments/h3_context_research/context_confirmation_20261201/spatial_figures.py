"""Spatial k2 diagnostics; all maps are dense oracle analysis."""

import json

import cv2
import matplotlib.pyplot as plt
import numpy as np
from common import ROI, SCENES, WORK
from figures import save
from matplotlib.patches import Rectangle
from scipy.stats import rankdata


def main():
    for scene in SCENES:
        geometry = json.loads((WORK / "data" / scene / "geometry.json").read_text())
        shape = (geometry["num_latent_frames"], 24, 42)
        data = np.load(WORK / "data" / scene / "k2.npz")
        final = np.load(WORK / "data" / scene / "dense_final.npy").astype(np.float64)
        repaired = np.square(final - data["mean"]).sum(1) / data["denominator"]
        improvement = data["L"] - repaired
        # The LightVAE 5-latent/17-output temporal tiles align target frame to latent time.
        spans = np.resize([1, 4, 4, 4, 4], shape[0])
        frame = geometry["num_frames"] // 2
        ti = int(np.searchsorted(np.cumsum(spans), frame, side="right"))
        image = np.load(WORK / "jobs" / scene / "dense/middle.npy")
        fig, axes = plt.subplots(1, 6, figsize=(17, 3.8), layout="constrained")
        axes[0].imshow(image)
        axes[0].set_title("Dense 中间帧")
        x1, y1, x2, y2 = ROI[scene][1]
        axes[0].add_patch(
            Rectangle(
                (x1 * 1344, y1 * 768),
                (x2 - x1) * 1344,
                (y2 - y1) * 768,
                fill=False,
                ec="#D55E00",
                lw=1.3,
            )
        )
        for ax, key in zip(axes[1:5], ["S", "V", "R", "L"]):
            ranks = (rankdata(data[key]) / len(data[key])).reshape(shape)
            im = ax.imshow(ranks[ti], cmap="viridis", vmin=0, vmax=1, interpolation="nearest")
            ax.set_title(key + " · 全视频分位")
        fig.colorbar(im, ax=list(axes[1:5]), shrink=0.55, label="分位")
        limit = float(np.quantile(abs(improvement), 0.98))
        im = axes[5].imshow(
            improvement.reshape(shape)[ti],
            cmap="RdBu",
            vmin=-limit,
            vmax=limit,
            interpolation="nearest",
        )
        axes[5].set_title("草稿损伤 − 均值损伤")
        fig.colorbar(im, ax=axes[5], shrink=0.55, label="正值为 oracle repair 改善")
        for ax in axes:
            ax.set_xticks([])
            ax.set_yticks([])
        fig.suptitle(f"{scene} · k=2 · latent t={ti} · dense oracle analysis", fontsize=13)
        save(fig, f"{scene}_k2_spatial")
        preview = cv2.imread(str(WORK / "assets" / f"{scene}_replay50_local.png"))
        cv2.imwrite(
            str(WORK / "assets" / f"{scene}_local_preview.jpg"),
            cv2.resize(preview, (2160, 720)),
        )
    print("SPATIAL_FIGURES_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
