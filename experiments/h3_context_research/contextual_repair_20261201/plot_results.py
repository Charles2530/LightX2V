"""Reproducible measured plots for repair, controls and oracle replay."""

import json
import shutil

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import SCENES, WORK
from matplotlib.font_manager import FontProperties
from scipy.stats import rankdata

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
plt.rcParams.update(
    {
        "font.family": FontProperties(fname=FONT).get_name(),
        "font.size": 9,
        "axes.unicode_minus": False,
        "svg.fonttype": "none",
    }
)
OUT = WORK / "assets"
OUT.mkdir(exist_ok=True)


def save(fig, name):
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT / f"{name}.{ext}", dpi=160, bbox_inches="tight")
    shutil.copy2(OUT / f"{name}.png", WORK / f"{name}.png")
    plt.close(fig)


def main():
    fig, axes = plt.subplots(3, 3, figsize=(11, 10), layout="constrained")
    for row, scene in enumerate(SCENES):
        for col, k in enumerate([1, 2, 3]):
            d = dict(np.load(WORK / "data" / scene / f"k{k}.npz"))
            ax = axes[row, col]
            c = rankdata(d["L"]) / len(d["L"])
            ids = np.argsort(c)
            image = ax.scatter(
                d["S"][ids],
                d["V"][ids],
                c=c[ids],
                s=0.35,
                cmap="viridis",
                vmin=0,
                vmax=1,
                rasterized=True,
            )
            ax.axvline(np.quantile(d["S"], 0.75), c="#D55E00", lw=0.8)
            ax.axhline(np.quantile(d["V"], 0.25), c="#D55E00", lw=0.8)
            ax.set(
                xscale="symlog",
                yscale="symlog",
                xlabel="S（含未来草稿）",
                ylabel="V",
                title=f"{scene} k{k}" + (" · S=L" if k == 3 else ""),
            )
    fig.colorbar(image, ax=axes.ravel().tolist(), shrink=0.5, label="冻结损伤 L 分位")
    fig.suptitle("dense oracle analysis · 大差低 V 与真实损伤")
    save(fig, "quadrant_scatter")
    fig, axes = plt.subplots(3, 4, figsize=(13, 8), layout="constrained")
    for row, scene in enumerate(SCENES):
        f = WORK / "data" / scene
        geom = json.loads((f / "geometry.json").read_text())
        shape = (geom["num_latent_frames"], 24, 42)
        draft = np.load(f / "drafts_raw.npy").astype(float)
        ti = shape[0] // 2
        axes[row, 0].imshow(np.load(WORK / "jobs" / scene / "dense/middle.npy"))
        axes[row, 0].set_title(scene + " · dense")
        for col, k in enumerate([1, 2, 3], 1):
            d = dict(np.load(f / f"k{k}.npz"))
            err = np.square(d["mean"].astype(float) - draft[-1]).sum(1) / d["denominator"]
            gain = d["L"] - err
            limit = np.quantile(abs(gain), 0.98)
            image = axes[row, col].imshow(
                gain.reshape(shape)[ti],
                cmap="RdBu",
                vmin=-limit,
                vmax=limit,
                interpolation="nearest",
            )
            axes[row, col].set_title(f"k{k} · 草稿损伤 − oracle损伤")
            fig.colorbar(image, ax=axes[row, col], shrink=0.65)
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("Oracle repair gain · 正值为改善 · 仅为上限")
    save(fig, "repair_gain_heatmap")
    history = json.loads((WORK / "training_history.json").read_text()) if (WORK / "training_history.json").exists() else []
    if history:
        fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
        for ax, scene in zip(axes, SCENES):
            for v, color in [(1, "#0072B2"), (2, "#D55E00")]:
                rows = [r for r in history if r["test"] == scene and r["version"] == v]
                for key, style in [("train_loss", "-"), ("validation_loss", "--")]:
                    ax.plot(
                        [r["epoch"] for r in rows],
                        [r[key] for r in rows],
                        style,
                        color=color,
                        label=f"v{v} " + key.replace("_loss", ""),
                    )
            ax.set(title="test " + scene, xlabel="epoch", ylabel="Smooth L1")
            ax.legend(frameon=False, fontsize=8)
            ax.grid(alpha=0.2)
        save(fig, "training_curves")
    if not (WORK / "replay_results.json").exists():
        return
    replay = json.loads((WORK / "replay_results.json").read_text())
    quality = json.loads((WORK / "quality_all.json").read_text())
    methods = [
        "A_S_direct",
        "B_R_direct",
        "C_R_oracle",
        "D_R_context",
        "E_three_oracle",
        "H_R_head_v1",
        "H_R_head_v2",
    ]
    colors = [
        "#999999",
        "#0072B2",
        "#D55E00",
        "#E69F00",
        "#CC79A7",
        "#56B4E9",
        "#009E73",
    ]
    fig, axes = plt.subplots(3, 4, figsize=(15, 10), layout="constrained")
    for row, scene in enumerate(SCENES):
        base = next(q for q in quality if q["scene"] == scene and q["tag"] == "dense")
        for col, (key, label) in enumerate(
            [
                ("latent_error_all", "归一化 latent 损伤"),
                ("pixel_L1_local", "局部像素 L1"),
                ("laplacian_error_local", "局部高频 L1误差"),
                ("musiq_local", "局部 MUSIQ"),
            ]
        ):
            ax = axes[row, col]
            for method, color in zip(methods, colors):
                rows = sorted(
                    [r for r in replay if r["scene"] == scene and r["method"] == method],
                    key=lambda r: r["target_budget"],
                )
                if not rows:
                    continue
                baseline = base.get(key, 0.0)
                ax.plot(
                    [0] + [r["actual_fraction"] * 100 for r in rows],
                    [baseline] + [r[key] for r in rows],
                    "-o",
                    ms=3,
                    label=method,
                    color=color,
                )
            ax.set(title=scene, xlabel="实际冻结比例（%）", ylabel=label)
            ax.grid(alpha=0.2)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=4,
        frameon=False,
        fontsize=8,
    )
    fig.suptitle("固定预算 oracle replay · 不代表真实推理速度")
    save(fig, "freeze_ratio_quality")
    fig, axes = plt.subplots(3, 5, figsize=(14, 8), layout="constrained")
    from matplotlib.colors import BoundaryNorm, ListedColormap

    palette = ListedColormap(["#dddddd", "#0072B2", "#D55E00"])
    norm = BoundaryNorm([-0.5, 0.5, 1.5, 2.5], 3)
    for row, scene in enumerate(SCENES):
        geom = json.loads((WORK / "data" / scene / "geometry.json").read_text())
        shape = (geom["num_latent_frames"], 24, 42)
        for col, method in enumerate(["A_S_direct", "B_R_direct", "C_R_oracle", "D_R_context", "E_three_oracle"]):
            import torch

            state = torch.load(
                WORK / "jobs" / scene / f"replay_50_{method}" / "replay_state.pt",
                weights_only=False,
                map_location="cpu",
            )
            image = axes[row, col].imshow(
                state["action"].numpy().reshape(shape)[shape[0] // 2],
                cmap=palette,
                norm=norm,
                interpolation="nearest",
            )
            axes[row, col].set_title(scene + "\n" + method)
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
    bar = fig.colorbar(image, ax=axes.ravel().tolist(), ticks=[0, 1, 2], shrink=0.5)
    bar.ax.set_yticklabels(["Active", "Direct", "Repair"])
    fig.suptitle("50%目标 · oracle replay 三动作空间分布")
    save(fig, "action_maps")
    print("PLOTS_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
