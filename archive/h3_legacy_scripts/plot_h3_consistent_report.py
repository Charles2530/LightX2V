"""Matplotlib figures for the repeated H3 experiment and event diagnostics."""

import csv
import json
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

out = Path(sys.argv[1])
(out / "images").mkdir(exist_ok=True)
rows = json.loads((out / "metrics/summary.json").read_text())
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "svg.fonttype": "none"})
ranked = sorted([r for r in rows if not r["original"] and r["task"] == "fl2av"], key=lambda r: r["wall_s"])
fig, ax = plt.subplots(figsize=(14, 0.38 * len(ranked) + 1.7))
y = np.arange(len(ranked))
walls = [r["wall_s"] for r in ranked]
dits = [r["dit_s"] for r in ranked]
ax.barh(y, walls, color="#dbe3ef", label="Total request")
ax.barh(y, dits, color="#3b82f6", label="DiT (part of total)")
ax.set_yticks(y, [r["name"] + f" (n={r['n']})" for r in ranked])
ax.invert_yaxis()
for i, w, d in zip(y, walls, dits):
    ax.text(w + 1, i, f"{w:.2f} / {d:.2f}", va="center", fontsize=9)
ax.set_xlim(0, max(walls) * 1.24)
ax.set_xlabel("Seconds per complete request; lower is faster")
ax.set_title("Consistent clapping input: single RTX 5090 steady FL2AV timing\nOne prompt/seed; n=1 groups are exploratory; speed is not a quality ranking", loc="left", pad=15)
ax.legend(loc="upper right")
ax.spines[["top", "right"]].set_visible(False)
ax.set_axisbelow(True)
ax.grid(axis="x", alpha=0.2)
fig.tight_layout()
fig.savefig(out / "images/speed_comparison.svg")
fig.savefig(out / "images/speed_comparison.png", dpi=150)
plt.close(fig)
events = json.loads((out / "metrics/event_diagnostics.json").read_text())
for r in events:
    folder = out / "diagnostics" / r["name"]
    with (folder / "audio_envelope.csv").open() as f:
        audio = list(csv.DictReader(f))
    with (folder / "visual_trace.csv").open() as f:
        visual = list(csv.DictReader(f))
    times = np.array([float(x["time_s"]) for x in audio])
    rms = np.array([float(x["rms"]) for x in audio])
    fig, axs = plt.subplots(2, 1, figsize=(13, 4.2), sharex=True, gridspec_kw={"height_ratios": [2, 1]})
    axs[0].plot(times, rms, lw=0.8, color="#0f766e", label="Audio RMS (10 ms window)")
    for i, t in enumerate(r["audio_event_times_s"]):
        axs[0].axvline(t, color="#0f766e", alpha=0.45, lw=0.7, label="Audio flux candidate" if i == 0 else None)
    for i, t in enumerate(r["visual_event_times_s"]):
        axs[0].axvline(t, color="#dc2626", alpha=0.65, lw=0.7, ls="--", label="Hand-merge candidate" if i == 0 else None)
    axs[0].set_ylabel("RMS amplitude")
    axs[0].legend(loc="upper right", fontsize=8)
    axs[1].step([float(x["time_s"]) for x in visual], [int(x["merge_proxy"]) for x in visual], where="post", color="#dc2626", lw=0.8)
    axs[1].set_yticks([-1, 0, 1], ["Unknown", "Separate", "Merged"])
    axs[1].set_xlabel("Seconds; media has not been shifted")
    axs[0].set_title(r["name"] + " — exploratory event traces, NOT a semantic synchronization score", loc="left")
    for ax in axs:
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="x", alpha=0.2)
    axs[1].set_xlim(0, max(r["video_duration_s"], r["audio_duration_s"]))
    fig.tight_layout()
    fig.savefig(folder / "timeline.svg")
    fig.savefig(folder / "timeline.png", dpi=140)
    plt.close(fig)
(out / "metrics/plot_version.json").write_text(json.dumps({"matplotlib": matplotlib.__version__, "numpy": np.__version__}, indent=2) + "\n")
