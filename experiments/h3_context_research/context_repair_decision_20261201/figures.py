"""Measured decision figures, with oracle and historical speed kept separate."""

import json
import shutil

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import ROI, SCENES, WORK
from matplotlib.font_manager import FontProperties

plt.rcParams.update(
    {
        "font.family": FontProperties(fname="/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc").get_name(),
        "font.size": 9,
        "axes.unicode_minus": False,
        "svg.fonttype": "none",
    }
)
OUT = WORK / "figures"
OUT.mkdir(exist_ok=True)


def save(fig, name):
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT / f"{name}.{ext}", dpi=160, bbox_inches="tight")
    plt.close(fig)


def main():
    fig, axes = plt.subplots(3, 6, figsize=(17, 8), layout="constrained")
    for row, scene in enumerate(SCENES):
        f = WORK / "data" / scene
        g = json.loads((f / "geometry.json").read_text())
        shape = (g["num_latent_frames"], 24, 42)
        ti = shape[0] // 2
        d = np.load(f / "risk_k2.npz")
        mask = np.load(f / "groups_k2.npz")["large_low"].reshape(shape)
        frame = WORK / "jobs" / scene / "dense/middle.npy"
        if frame.exists():
            axes[row, 0].imshow(np.load(frame))
        axes[row, 0].set_title(scene + " dense")
        for col, key in enumerate(["d23", "V", "B", "R_direct"], 1):
            image = axes[row, col].imshow(
                np.log1p(d[key].reshape(shape)[ti]),
                cmap="magma",
                interpolation="nearest",
            )
            axes[row, col].set_title(key + " log1p")
            fig.colorbar(image, ax=axes[row, col], shrink=0.55)
        axes[row, 5].imshow(mask[ti], vmin=0, vmax=1, cmap="Greens")
        axes[row, 5].set_title("d23高且V低")
        for ax in axes[row]:
            ax.set_xticks([])
            ax.set_yticks([])
    fig.suptitle("k2 · dense oracle analysis · 同一目标token映射")
    save(fig, "risk_heatmaps")
    shutil.copy2(OUT / "risk_heatmaps.png", WORK / "risk_heatmaps.png")
    rows = json.loads((WORK / "predictor_metrics.json").read_text())
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
    for ax, scene in zip(axes, SCENES):
        for method in [
            "oracle",
            "spatial_distance",
            "reference_blend",
            "ridge_self",
            "ridge_spatial",
            "ridge_spatial_reference_temporal",
        ]:
            rr = sorted(
                [r for r in rows if r["scene"] == scene and r["group"] == "large_low" and r["method"] == method],
                key=lambda r: r["k"],
            )
            if rr:
                ax.plot(
                    [r["k"] for r in rr],
                    [r["oracle_recovery"] for r in rr],
                    "-o",
                    ms=3,
                    label=method,
                )
        ax.axhline(0.5, color="black", ls="--", lw=0.8)
        ax.set_yscale("symlog", linthresh=0.5)
        ax.set_ylim(top=1.15)
        ax.set(title=scene, xlabel="决策步", ylabel="Oracle收益恢复比例")
        ax.grid(alpha=0.2)
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=3,
        frameon=False,
        fontsize=8,
    )
    save(fig, "oracle_recovery")
    if not (WORK / "method_comparison.json").exists():
        return
    quality = json.loads((WORK / "method_comparison.json").read_text())
    methods = [
        "S_direct",
        "V_direct",
        "R_direct",
        "R_oracle",
        "R_analytic",
        "R_ridge",
        "three_oracle",
    ]
    fig, axes = plt.subplots(3, 4, figsize=(15, 10), layout="constrained")
    for row, scene in enumerate(SCENES):
        for col, (key, title) in enumerate(
            [
                ("latent_squared_error_all", "latent平方损伤"),
                ("pixel_L1_local", "局部像素L1"),
                ("laplacian_error_local", "局部高频误差"),
                ("musiq_local", "局部MUSIQ"),
            ]
        ):
            ax = axes[row, col]
            for method in methods:
                rr = sorted(
                    [r for r in quality if r["scene"] == scene and r["phase"] == "replay" and r["method"] == method],
                    key=lambda r: r["target_budget"],
                )
                if rr:
                    ax.plot(
                        [r["actual_fraction"] * 100 for r in rr],
                        [r[key] for r in rr],
                        "-o",
                        ms=3,
                        label=method,
                    )
            ax.set(title=scene, xlabel="实际提交比例（%）", ylabel=title)
            ax.grid(alpha=0.2)
    fig.legend(
        *axes[0, 0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=4,
        frameon=False,
        fontsize=8,
    )
    fig.suptitle("Oracle replay · 固定预算 · 不代表真实速度")
    save(fig, "budget_quality")
    # Same batch/decision/selection, four submission values, native fixed ROI.
    fig, axes = plt.subplots(3, 5, figsize=(13, 8), layout="constrained")
    for row, scene in enumerate(SCENES):
        x1, y1, x2, y2 = ROI[scene][1]
        x1, y1, x2, y2 = int(x1 * 1344), int(y1 * 768), int(x2 * 1344), int(y2 * 768)
        for col, (tag, label) in enumerate(
            [
                ("local_k2_direct", "Direct"),
                ("local_k2_oracle", "Oracle mean"),
                ("local_k2_best_analytic", "Best analytic"),
                ("local_k2_ridge", "LOSO ridge"),
                ("dense", "Dense"),
            ]
        ):
            path = WORK / "jobs" / scene / tag / "middle.npy"
            if path.exists():
                axes[row, col].imshow(np.load(path)[y1:y2, x1:x2])
            axes[row, col].set_title(scene + "\n" + label)
            axes[row, col].set_xticks([])
            axes[row, col].set_yticks([])
    fig.suptitle("k2大差低V token替换，其余token保持dense · dense oracle analysis")
    save(fig, "local_comparison")
    import torch

    fig, axes = plt.subplots(1, 3, figsize=(10, 3.3), layout="constrained")
    for ax, scene in zip(axes, SCENES):
        vals = []
        for method in ["R_direct", "R_oracle", "R_ridge", "three_oracle"]:
            state = torch.load(
                WORK / "jobs" / scene / f"replay_50_{method}/replay_state.pt",
                map_location="cpu",
                weights_only=False,
            )
            action = state["action"].numpy()
            vals.append([(action == j).mean() for j in [1, 2, 0]])
        vals = np.array(vals)
        bottom = np.zeros(4)
        for index, (label, color) in enumerate([("Direct", "#0072B2"), ("Repair", "#D55E00"), ("Active", "#cccccc")]):
            ax.bar(np.arange(4), vals[:, index], bottom=bottom, label=label, color=color)
            bottom += vals[:, index]
        ax.set_xticks(np.arange(4), ["R-direct", "Oracle", "R-ridge", "Three"], rotation=25)
        ax.set(title=scene, ylim=(0, 1), ylabel="目标token比例")
    fig.legend(
        *axes[0].get_legend_handles_labels(),
        loc="outside lower center",
        ncol=3,
        frameon=False,
    )
    save(fig, "action_ratios")
    hist = json.loads((WORK / "historical_online_results.json").read_text())["rows"]
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.5), layout="constrained")
    for ax, scene in zip(axes, SCENES):
        rr = [r for r in hist if r["scene"] == scene]
        for r in rr:
            ax.scatter(
                r["request_s"],
                r["musiq_full"],
                marker="o" if r["strategy"] == "A" else "x",
                s=35,
            )
            ax.annotate(
                r["strategy"] + str(r["budget"]),
                (r["request_s"], r["musiq_full"]),
                fontsize=7,
                xytext=(3, 2),
                textcoords="offset points",
            )
        ax.set(title=scene, xlabel="历史真实请求时间（s）", ylabel="历史全图MUSIQ")
        ax.grid(alpha=0.2)
    fig.suptitle("历史真实推理速度–质量 · 新Repair未通过上线门槛，无新速度点")
    save(fig, "speed_quality_pareto")
    print("FIGURES_COMPLETE", flush=True)


if __name__ == "__main__":
    main()
