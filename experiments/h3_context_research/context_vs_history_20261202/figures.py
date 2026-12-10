"""Plots from saved measurements; full-frame and local identical-frame comparisons."""

import csv

import cv2
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from common import ROI, SCENES, WORK

OUT = WORK / "figures"
OUT.mkdir(exist_ok=True)
COLORS = {"A": "#6b7280", "B": "#d97706", "C": "#2563eb", "C_shuffle": "#a855f7", "dense": "#111827", "freeze": "#0891b2"}


def read(name):
    return list(csv.DictReader((WORK / name).open()))


def save(fig, name):
    fig.savefig(OUT / f"{name}.png", dpi=180, bbox_inches="tight")
    fig.savefig(OUT / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def summary():
    r = read("offline_metrics.csv")
    fig, axs = plt.subplots(2, 3, figsize=(13, 7))
    for col, scene in enumerate(SCENES):
        for row, k in enumerate(["2", "3"]):
            ax = axs[row, col]
            sub = {x["method"]: x for x in r if x["scene"] == scene and x["k"] == k and x["region"] == "all"}
            methods = ["A", "B", "C", "C_shuffle"]
            base = float(sub["A"]["mean_target_squaredL2"])
            values = [100 * (float(sub[m]["mean_target_squaredL2"]) / base - 1) for m in methods]
            ax.bar(methods, values, color=[COLORS[m] for m in methods])
            ax.axhline(0, color="black", lw=0.7)
            ax.set(title=f"{scene} after forward {k}", ylabel="Target mean squared error change vs A (%)")
    fig.tight_layout()
    save(fig, "error_change")
    p = read("paired_comparison.csv")
    fig, axs = plt.subplots(1, 3, figsize=(14, 4))
    for ax, scene in zip(axs, SCENES):
        sub = [x for x in p if x["scene"] == scene and x["comparison"] == "C_vs_B" and x["region"] != "large_low"]
        labels = [x["k"] + ":" + x["region"] for x in sub]
        y = np.arange(len(sub))
        g = np.array([100 * float(x["gain"]) for x in sub])
        lo = np.array([100 * float(x["gain_ci_low"]) for x in sub])
        hi = np.array([100 * float(x["gain_ci_high"]) for x in sub])
        ax.errorbar(g, y, xerr=[g - lo, hi - g], fmt="o", color=COLORS["C"])
        ax.set_yticks(y, labels)
        ax.axvline(0, c="black", lw=0.7)
        ax.set(title=scene, xlabel="C vs B paired branch risk gain (%)")
    fig.tight_layout()
    save(fig, "context_gain_ci")
    if (WORK / "real_timing_summary.csv").exists():
        t = read("real_timing_summary.csv")
        fig, axs = plt.subplots(1, 3, figsize=(13, 4))
        for ax, scene in zip(axs, SCENES):
            sub = {x["method"]: x for x in t if x["scene"] == scene}
            methods = [m for m in ["dense", "freeze", "B", "C"] if m in sub]
            ax.bar(methods, [float(sub[m]["request_mean_s"]) for m in methods], yerr=[float(sub[m]["request_std_s"] or 0) for m in methods], color=[COLORS[m] for m in methods], capsize=3)
            ax.set(title=scene, ylabel="Full request seconds")
        fig.tight_layout()
        save(fig, "real_request_latency")
        fig, axs = plt.subplots(1, 3, figsize=(13, 4))
        for ax, scene in zip(axs, SCENES):
            sub = [x for x in t if x["scene"] == scene and "matched" not in x["method"]]
            for x in sub:
                if not x.get("musiq_local"):
                    continue
                ax.scatter(float(x["request_mean_s"]), float(x["musiq_local"]), c=COLORS.get(x["method"], "gray"))
                ax.annotate(
                    x["method"],
                    (float(x["request_mean_s"]), float(x["musiq_local"])),
                    xytext={"dense": (5, 5), "freeze": (-35, -16), "B": (5, 12), "C": (5, -24)}.get(x["method"], (3, 3)),
                    textcoords="offset points",
                )
            ax.set(title=scene, xlabel="Measured request seconds", ylabel="Local MUSIQ")
        fig.tight_layout()
        save(fig, "speed_quality_pareto")
    if (WORK / "active_curves.csv").exists():
        c = read("active_curves.csv")
        fig, axs = plt.subplots(1, 3, figsize=(13, 4))
        for ax, scene in zip(axs, SCENES):
            for method in ["freeze", "B", "C"]:
                sub = [x for x in c if x["scene"] == scene and x["method"] == method]
                if not sub:
                    continue
                n = float(sub[0]["active"])
                ax.plot([int(x["forward"]) for x in sub], [float(x["active"]) / n for x in sub], label=method, marker={"freeze": "o", "B": "s", "C": "x"}[method])
            ax.set(title=scene, xlabel="Forward", ylabel="Active target fraction", xticks=[1, 2, 3, 4])
            ax.legend()
        fig.tight_layout()
        save(fig, "active_fraction")


def read_frame(p, index):
    cap = cv2.VideoCapture(str(p))
    cap.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, img = cap.read()
    cap.release()
    assert ok, p
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def crop_figures():
    for scene in SCENES:
        p = WORK / "jobs" / scene / "dense/video.mp4"
        if not p.exists():
            continue
        cap = cv2.VideoCapture(str(p))
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        coords = ROI[scene][1]
        x1, y1, x2, y2 = [int(v * s) for v, s in zip(coords, [1344, 768, 1344, 768])]
        for k in [2, 3]:
            names = [("dense", "Dense final"), (f"replay_k{k}_A", "Direct A"), (f"replay_k{k}_B", "Own history B"), (f"replay_k{k}_C", "Context C"), (f"replay_k{k}_oracle_half0", "Oracle half0")]
            if not all((WORK / "jobs" / scene / tag / "video.mp4").exists() for tag, _ in names):
                continue
            ids = np.minimum(((np.arange(4) + 0.5) * n / 4).astype(int), n - 1)
            fig, axs = plt.subplots(len(names), 4, figsize=(11, 2.0 * len(names)))
            for row, (tag, label) in enumerate(names):
                for col, index in enumerate(ids):
                    im = read_frame(WORK / "jobs" / scene / tag / "video.mp4", int(index))
                    axs[row, col].imshow(im[y1:y2, x1:x2])
                    axs[row, col].axis("off")
                    if row == 0:
                        axs[row, col].set_title(f"Frame {index}")
                    if col == 0:
                        axs[row, col].text(-0.03, 0.5, label, rotation=90, ha="right", va="center", transform=axs[row, col].transAxes)
            fig.suptitle(f"{scene} forward{k}: same 10% submission mask; oracle replay")
            fig.tight_layout()
            save(fig, f"{scene}_replay_k{k}_crops")
        names = [("dense", "Dense"), ("freeze", "Freeze"), ("A_matched", "A fixed"), ("B_matched", "B fixed"), ("C_matched", "C fixed")]
        if not all((WORK / "jobs" / scene / tag / "video.mp4").exists() for tag, _ in names):
            continue
        ids = np.minimum(((np.arange(16) + 0.5) * n / 16).astype(int), n - 1)
        # Scientific contact sheets at original crop resolution; each column an actual distinct frame.
        tiles = []
        for tag, label in names:
            images = []
            for idx in ids:
                im = read_frame(WORK / "jobs" / scene / tag / "video.mp4", int(idx))[y1:y2, x1:x2]
                h, w = im.shape[:2]
                tile = cv2.resize(im, (160, round(h * 160 / w)), interpolation=cv2.INTER_AREA)
                tile = cv2.copyMakeBorder(tile, 24, 0, 0, 0, cv2.BORDER_CONSTANT, value=(255, 255, 255))
                cv2.putText(tile, f"{label} f{idx}", (3, 16), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1, cv2.LINE_AA)
                images.append(tile)
            tiles.append(np.concatenate(images, 1))
        canvas = np.concatenate(tiles, 0)
        cv2.imwrite(str(OUT / f"{scene}_online_local16.png"), cv2.cvtColor(canvas, cv2.COLOR_RGB2BGR))
        fig, axs = plt.subplots(len(names), 4, figsize=(11, 2 * len(names)))
        for row, (tag, label) in enumerate(names):
            for col, index in enumerate(ids[[1, 5, 9, 13]]):
                im = read_frame(WORK / "jobs" / scene / tag / "video.mp4", int(index))
                axs[row, col].imshow(im[y1:y2, x1:x2])
                axs[row, col].axis("off")
                if row == 0:
                    axs[row, col].set_title(f"Frame {index}")
                if col == 0:
                    axs[row, col].text(-0.03, 0.5, label, rotation=90, ha="right", va="center", transform=axs[row, col].transAxes)
        fig.suptitle(scene + " controlled real inference: same exact native/extra IDs")
        fig.tight_layout()
        save(fig, f"{scene}_online_crops")


if __name__ == "__main__":
    summary()
    crop_figures()
