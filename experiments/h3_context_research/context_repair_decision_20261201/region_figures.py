"""Six fixed-region draft/mean/residual diagnostic plots."""

import json

import matplotlib.pyplot as plt
import numpy as np
from common import ROI, SCENES, WORK
from figures import save
from predictors import ring


def main():
    fig, axes = plt.subplots(6, 4, figsize=(12, 17), layout="constrained")
    row = 0
    for scene in SCENES:
        f = WORK / "data" / scene
        g = json.loads((f / "geometry.json").read_text())
        shape = (g["num_latent_frames"], 24, 42)
        draft = np.load(f / "drafts_raw.npy")[1].reshape(*shape, 96)
        mean = np.load(f / "risk_k2.npz")["mu"].reshape(*shape, 96)
        den = float(np.load(f / "risk_k2.npz")["denominator"])
        ti = shape[0] // 2
        truth = np.linalg.norm(mean - draft, axis=-1) / np.sqrt(den)
        spatial = np.linalg.norm(ring(draft) - draft, axis=-1) / np.sqrt(den)
        for region, box in [
            (ROI[scene][0], ROI[scene][1]),
            ("background", [0.0, 0.05, 0.24, 0.95]),
        ]:
            x1, y1, x2, y2 = box
            px = [int(x1 * 1344), int(y1 * 768), int(x2 * 1344), int(y2 * 768)]
            xx1, yy1, xx2, yy2 = px
            for col, label in enumerate(["draft", "mean"]):
                image = np.load(WORK / "jobs" / scene / f"diagnostic_k2_{label}" / "middle.npy")
                axes[row, col].imshow(image[yy1:yy2, xx1:xx2])
                axes[row, col].set_title(scene + " " + region + "\n" + label)
            gx1, gy1, gx2, gy2 = (
                int(x1 * 42),
                int(y1 * 24),
                max(int(x2 * 42), int(x1 * 42) + 1),
                max(int(y2 * 24), int(y1 * 24) + 1),
            )
            limit = max(float(np.quantile(truth, 0.95)), float(np.quantile(spatial, 0.95)))
            for col, array, label in [
                (2, truth, "真实残差范数"),
                (3, spatial, "邻居预测残差范数"),
            ]:
                image = axes[row, col].imshow(
                    array[ti, gy1:gy2, gx1:gx2],
                    cmap="magma",
                    vmin=0,
                    vmax=limit,
                    interpolation="nearest",
                )
                axes[row, col].set_title(label)
                fig.colorbar(image, ax=axes[row, col], shrink=0.6)
            for ax in axes[row]:
                ax.set_xticks([])
                ax.set_yticks([])
            row += 1
    fig.suptitle("k2 · 仅当前上下文 vs 未来分支均值标签 · 背景显示固定左侧ROI")
    save(fig, "region_residuals")
    print("REGION_FIGURES_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
