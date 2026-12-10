"""Plot actual FP8-minus-FP16 quality CIs from the 96 paired decoder replays."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "stage5/vae_accept/quality_paired.json"
rows = [row for row in json.loads(SOURCE.read_text()) if row["category"] == "all"]
keys = ["subject_consistency", "background_consistency", "musiq", "aesthetic", "laplacian_log_mean"]
labels = ["Subject consistency", "Background consistency", "MUSIQ", "Aesthetic", "Laplacian sharpness"]
assert len(rows) == 10 and all(row["n_pairs"] == 48 for row in rows)
output = HERE / "assets"
output.mkdir(exist_ok=True)
fig, ax = plt.subplots(figsize=(8.6, 4.2), layout="constrained")
ax.axvspan(-0.25, 0.25, color="#e8edf2", alpha=0.8, label="Preregistered equivalence band")
ax.axvline(0, color="0.65", linewidth=0.8)
for source, offset, color in [("HHHH", -0.13, "#205c99"), ("HH", 0.13, "#d26b2e")]:
    selected = [next(row for row in rows if row["source"] == source and row["metric"] == metric) for metric in keys]
    means = [row["mean_delta_sigma"] for row in selected]
    low = [mean - row["ci95_sigma"][0] for row, mean in zip(selected, means)]
    high = [row["ci95_sigma"][1] - mean for row, mean in zip(selected, means)]
    ax.errorbar(means, [index + offset for index in range(len(keys))], xerr=[low, high], marker="o", linestyle="none", capsize=3, markersize=5, color=color, label=f"{source}: 48 paired inputs")
ax.set_yticks(range(len(labels)), labels)
ax.invert_yaxis()
ax.set(xlim=(-0.32, 0.32), xlabel="FP8 minus FP16 / frozen HHHH seed sigma")
ax.set_title("LightVAE core FP8: paired 95% bootstrap intervals", fontsize=12)
ax.grid(axis="x", alpha=0.2)
ax.legend(loc="lower right", fontsize=8, framealpha=0.95)
for suffix in ["png", "svg", "pdf"]:
    fig.savefig(output / ("vae_quality_ci." + suffix), dpi=180)
plt.close(fig)
with (output / "vae_quality_ci.csv").open("w", newline="") as stream:
    fields = ["source", "metric", "n_pairs", "mean_delta_sigma", "ci95_lower_sigma", "ci95_upper_sigma", "equivalent_pm025sigma"]
    writer = csv.DictWriter(stream, fieldnames=fields)
    writer.writeheader()
    for row in rows:
        writer.writerow({key: row[key] for key in fields if key in row} | {"ci95_lower_sigma": row["ci95_sigma"][0], "ci95_upper_sigma": row["ci95_sigma"][1]})
print("VAE CI figure exported from 10 actual paired intervals")
