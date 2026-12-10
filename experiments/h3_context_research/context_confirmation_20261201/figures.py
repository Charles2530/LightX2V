"""Measured ROC/PR, oracle-loss reliability and S/V disagreement figures."""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from common import SCENES, WORK, quadrants
from matplotlib.font_manager import FontProperties
from scipy.stats import rankdata

FONT = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
plt.rcParams.update(
    {
        "font.family": FontProperties(fname=FONT).get_name(),
        "font.size": 10,
        "axes.unicode_minus": False,
        "svg.fonttype": "none",
    }
)
OUT = WORK / "assets"
OUT.mkdir(exist_ok=True)
COLORS = {"S": "#0072B2", "V": "#E69F00", "R": "#009E73", "S_causal": "#CC79A7"}


def save(fig, name):
    for ext in ["png", "pdf", "svg"]:
        fig.savefig(OUT / f"{name}.{ext}", dpi=180)
    plt.close(fig)


def main():
    metrics = json.loads((WORK / "statistics/metrics.json").read_text())
    reliability = json.loads((WORK / "statistics/reliability.json").read_text())
    for scene in SCENES:
        for k in [1, 2, 3]:
            d = np.load(WORK / "data" / scene / f"k{k}.npz")
            curves = np.load(WORK / "statistics" / f"{scene}_k{k}_all_curves.npz")
            title = f"{scene} · 第{k}次前向"
            rows = [r for r in metrics if r["scene"] == scene and r["k"] == k and r["region"] == "all"]
            for kind in ["roc", "pr"]:
                fig, ax = plt.subplots(figsize=(4.8, 4), layout="constrained")
                for r in rows:
                    score = r["score"]
                    value = r["auroc"] if kind == "roc" else r["pr_auc_ap"]
                    label = f"{score} {value:.3f}"
                    if score == "S" and k == 3:
                        label += " (S=L)"
                    if kind == "roc":
                        x, y = curves[score + "_fpr"], curves[score + "_tpr"]
                    else:
                        x, y = curves[score + "_recall"], curves[score + "_precision"]
                    ax.plot(x, y, color=COLORS[score], label=label, lw=1.6)
                if kind == "roc":
                    ax.plot([0, 1], [0, 1], color="gray", lw=0.7, ls="--")
                    ax.set_xlabel("假阳性率")
                    ax.set_ylabel("真阳性率")
                else:
                    ax.axhline(0.25, color="gray", lw=0.7, ls="--")
                    ax.set_xlabel("召回率")
                    ax.set_ylabel("精确率")
                ax.set(xlim=(0, 1), ylim=(0, 1.01), title=title)
                ax.legend(frameon=False, fontsize=9)
                ax.grid(alpha=0.15)
                save(fig, f"{scene}_k{k}_{kind}")
            fig, ax = plt.subplots(figsize=(5.1, 4.2), layout="constrained")
            colour = rankdata(d["L"]) / len(d["L"])
            order = np.argsort(colour)
            im = ax.scatter(
                d["S"][order],
                d["V"][order],
                c=colour[order],
                cmap="viridis",
                vmin=0,
                vmax=1,
                s=0.5,
                linewidths=0,
                rasterized=True,
            )
            ax.set_xscale("symlog", linthresh=0.001)
            ax.set_yscale("symlog", linthresh=0.001)
            ax.axvline(np.quantile(d["S"], 0.75), color="#D55E00", lw=0.9)
            ax.axhline(np.quantile(d["V"], 0.25), color="#D55E00", lw=0.9)
            mask = quadrants(d["S"], d["V"], True)["S_high_V_low"]
            frac = (d["L"][mask] > np.quantile(d["L"], 0.75)).mean() if mask.any() else np.nan
            ax.set_title(title + f"\n大S低V {int(mask.sum())} token，高L比例 {frac:.1%}")
            ax.set_xlabel("S（归一化平方相邻差，含未来草稿）")
            ax.set_ylabel("V（归一化条件分支方差）")
            fig.colorbar(im, ax=ax, label="L 分位")
            save(fig, f"{scene}_k{k}_quadrants")
            fig, axes = plt.subplots(1, 2, figsize=(8.6, 3.3), layout="constrained")
            for score, color in COLORS.items():
                rr = [r for r in reliability if (r["scene"], r["k"], r["region"], r["score"]) == (scene, k, "all", score)]
                if not rr:
                    continue
                axes[0].plot(
                    [r["decile"] for r in rr],
                    [r["loss_mean"] for r in rr],
                    "-o",
                    ms=3,
                    color=color,
                    label=score,
                )
                axes[1].plot(
                    [r["decile"] for r in rr],
                    [r["high_loss_fraction"] for r in rr],
                    "-o",
                    ms=3,
                    color=color,
                    label=score,
                )
            for ax in axes:
                ax.set_xlabel("分数从低到高的十分位")
                ax.grid(alpha=0.15)
            axes[0].set_ylabel("实际平均冻结损伤 L")
            axes[1].set_ylabel("实际高损伤比例")
            axes[1].axhline(0.25, color="gray", ls="--", lw=0.7)
            fig.legend(
                *axes[0].get_legend_handles_labels(),
                loc="outside upper center",
                ncol=4,
                frameon=False,
            )
            axes[0].set_title(title)
            axes[1].set_ylim(0, 1)
            save(fig, f"{scene}_k{k}_reliability")
    print("FIGURES_COMPLETE 36 PNG/PDF/SVG figures", flush=True)


if __name__ == "__main__":
    main()
