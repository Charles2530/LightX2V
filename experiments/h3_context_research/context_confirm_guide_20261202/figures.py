"""Data-faithful experimental plots; original CSV/spec plus editable SVG/PDF/PNG."""

import csv
import sys

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from common import ROI, SPLITS, WORK, write

OUT = WORK / "figures"
OUT.mkdir(exist_ok=True)
sys.path.insert(0, str(WORK / "chart_dependencies"))
from figure_source import figure_charts as chart
from figure_source.figure_chart_source import export_source


def read(name):
    p = WORK / name
    return list(csv.DictReader(p.open())) if p.exists() else []


def render(name, headers, rows, spec, title):
    import io

    out = OUT / name
    out.mkdir(exist_ok=True)
    stream = io.StringIO()
    wr = csv.writer(stream)
    wr.writerow(headers)
    wr.writerows(rows)
    data = stream.getvalue()
    (out / "data.csv").write_text(data)
    write(out / "chart.json", spec)
    chart.render_chart(data, spec, title, output_dir=out)
    (out / "plot.py").write_bytes(export_source(data, spec, title))


def save(fig, name):
    for ext in ["png", "svg", "pdf"]:
        fig.savefig(OUT / f"{name}.{ext}", dpi=180, bbox_inches="tight")
    plt.close(fig)


def main():
    cov = read("test_coverage.csv")
    if cov:
        methods = ["A1", "A2_same025", "A2_local025", "A2_adaptive", "A3", "A4", "A5"]
        rows = []
        for scene in SPLITS["test"]:
            values = []
            for m in methods:
                sub = [r for r in cov if r["scene"] == scene and r["k"] == "1" and r["point"] == "1" and r["region"] == "all" and r["method"] == m]
                values.append(100 * np.mean([float(r["verified_fraction_full"]) for r in sub]))
            rows.append([scene, *values])
        render(
            "first_step_verified_coverage",
            ["prompt", *methods],
            rows,
            dict(type="bar", x="prompt", series=methods, y_label="Verified candidate coverage (% full video)", width_inches=10, height_inches=4, style="paper"),
            "First forward: frozen calibration thresholds; before row bucketing",
        )
    curves = read("test_coverage_curves.csv")
    if curves:
        fig, axs = plt.subplots(1, 4, figsize=(15, 3.6))
        for ax, scene in zip(axs, SPLITS["test"]):
            for name in ["A0", "A1", "A2_local025", "A3", "A4", "A5"]:
                sub = [r for r in curves if r["scene"] == scene and r["k"] == "1" and r["method"] == name and r["seed"] == "0"]
                ax.plot([100 * float(r["coverage"]) for r in sub], [float(r["error_p95"]) for r in sub], label=name)
            ax.set(title=scene, xlabel="Coverage (%)", ylabel="95th percentile normalized MSE", yscale="log")
            ax.legend(fontsize=6)
        fig.tight_layout()
        save(fig, "coverage_error_curves")
    pilot = read("pilot_metrics.csv")
    if pilot:
        scenes = ["I02_FACE", "F01_CLAP", *SPLITS["calibration"]]
        fig, axs = plt.subplots(2, 3, figsize=(13, 7))
        for ax, scene in zip(axs.flat, scenes):
            sub = [r for r in pilot if r["scene"] == scene and r["point"] == "1" and r["region"] == "all" and r["group"] == "late" and r["beta"] == "0.75" and r["source"].startswith("native")]
            names = ["B1", "B2", "B3", "B4"]
            vals = [np.mean([100 * float(r["net_fraction_full"]) for r in sub if r["method"] == name]) if any(r["method"] == name for r in sub) else 0 for name in names]
            ax.bar(names, vals, color=["#0072b2", "#e69f00", "#cc79a7", "#999999"])
            ax.axhline(0, color="black", lw=0.6)
            ax.set(title=scene, ylabel="Net qualified (% full video)")
        fig.suptitle("Paired forward3, same S/U; late layers 48/49, beta0.75")
        fig.tight_layout()
        save(fig, "paired_guidance_net_gain")
    main = read("main_table.csv")
    if main:
        names = ["dense", "HHH", "freeze", "first", "verify", "guide", "joint"]
        sub = {r["method"]: r for r in main if r["point"] == "1"}
        chosen = [m for m in names if m in sub]
        render(
            "full_request_latency",
            ["method", "seconds", "repeatSD"],
            [[m, float(sub[m]["request_mean_s"]), float(sub[m].get("request_repeat_sd_mean_s") or 0)] for m in chosen],
            dict(
                type="bar",
                x="method",
                series=["seconds"],
                error_columns=["repeatSD"],
                error_label="Mean within-input repeat SD",
                y_label="Full request seconds",
                width_inches=9,
                height_inches=4,
                style="paper",
            ),
            "Held-out4prompts x2seeds: real inference",
        )
        fig, ax = plt.subplots(figsize=(8, 5))
        for m in chosen:
            if not sub[m].get("musiq_local"):
                continue
            x = float(sub[m]["request_mean_s"])
            y = float(sub[m]["musiq_local"])
            ax.scatter(x, y)
            ax.annotate(m, (x, y), textcoords="offset points", xytext=(4, 4))
        ax.set(xlabel="Full request seconds", ylabel="Local MUSIQ", title="Held-out test: actual speed and local quality")
        save(fig, "speed_quality_pareto")
    active = read("active_curves.csv")
    if active:
        fig, axs = plt.subplots(1, 4, figsize=(14, 3.6))
        for ax, scene in zip(axs, SPLITS["test"]):
            for m in ["freeze", "first", "verify", "guide", "joint"]:
                sub = [r for r in active if r["point"] == "1" and r["scene"] == scene and r["seed"] == "0" and r["method"] == m]
                if not sub:
                    continue
                n = float(sub[0]["active_rows"])
                ax.plot([int(r["forward"]) for r in sub], [float(r["active_rows"]) / n for r in sub], marker=".", label=m)
            ax.set(title=scene, xlabel="Forward", ylabel="Active target fraction", xticks=[1, 2, 3, 4])
            ax.legend(fontsize=6)
        fig.tight_layout()
        save(fig, "active_fraction")
    # Contact sheets preserve same frame index across all methods.
    for scene in ["I02_FACE", "F01_CLAP", *SPLITS["test"]]:
        key = scene + "_seed0"
        base = WORK / "jobs" / key / "dense/video.mp4"
        if not base.exists():
            continue
        cap = cv2.VideoCapture(str(base))
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        cap.release()
        tags = (
            ["dense", "HHH", "freeze", "first", "guide", "joint", "draft3_C0", "draft3_C1", "draft3_C2", "draft3_B1"]
            if scene in ["I02_FACE", "F01_CLAP"]
            else ["dense", "HHH", "freeze", "first", "verify", "guide", "joint"]
        )
        tags = [tag for tag in tags if (WORK / "jobs" / key / tag / "video.mp4").exists()]
        x, y, x2, y2 = ROI[scene][1]
        x, y, x2, y2 = [int(v * s) for v, s in zip([x, y, x2, y2], [1344, 768, 1344, 768])]
        indices = np.minimum(((np.arange(4) + 0.5) * count / 4).astype(int), count - 1)
        fig, axs = plt.subplots(len(tags), 4, figsize=(12, 2 * len(tags)), squeeze=False)
        for row, tag in enumerate(tags):
            cap = cv2.VideoCapture(str(WORK / "jobs" / key / tag / "video.mp4"))
            for col, index in enumerate(indices):
                cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
                ok, im = cap.read()
                assert ok
                axs[row, col].imshow(cv2.cvtColor(im[y:y2, x:x2], cv2.COLOR_BGR2RGB))
                axs[row, col].axis("off")
                if row == 0:
                    axs[row, col].set_title(f"Frame {index}")
                if col == 0:
                    axs[row, col].text(-0.03, 0.5, tag, rotation=90, ha="right", va="center", transform=axs[row, col].transAxes)
            cap.release()
        fig.suptitle(scene + (": training-scene real inference + paired draft3 analysis" if scene in ["I02_FACE", "F01_CLAP"] else ": real closed-loop inference"))
        fig.tight_layout()
        save(fig, scene + "_local_crops")
    print("FIGURES_DONE", flush=True)


if __name__ == "__main__":
    main()
