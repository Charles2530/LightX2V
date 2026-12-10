"""Export six actual, direction-adjusted paired intervals for HHH_t vs HHH."""

import csv
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

HERE = Path(__file__).resolve().parent
SOURCE = HERE.parent / "stage5/frontier/automatic_gate3.json"
gate = json.loads(SOURCE.read_text())[0]
rows = gate["primary_tests"]
labels = ["Subject consistency", "Background consistency", "MUSIQ", "Aesthetic", "Laplacian sharpness", "LUFS absolute deviation"]
assert gate["variant"] == "HHH_t" and len(rows) == 6
assert all(row["n_pairs"] == 48 and row["reference"] == "HHH" for row in rows)
plt.rcParams.update({"font.family": "serif", "font.serif": ["DejaVu Serif"], "font.size": 10, "pdf.fonttype": 42, "svg.fonttype": "none"})
fig, (ax, values) = plt.subplots(1, 2, figsize=(9.0, 4.2), gridspec_kw={"width_ratios": [4.5, 2.2]}, layout="constrained")
ax.axvspan(-0.62, -0.5, color="#f5e4e0")
ax.axvline(-0.5, color="#a54638", linestyle="--", linewidth=1.2)
ax.axvline(0, color="0.65", linewidth=0.8)
csv_rows = []
for index, row in enumerate(rows):
    direction = 1 if row["higher_is_better"] else -1
    mean = direction * row["mean_delta_sigma"]
    lower, upper = row["oriented_ci_sigma"]
    assert lower <= mean <= upper and row["noninferiority"] == (lower >= -0.5)
    color = "#205c99" if mean >= 0 else "#ba632d"
    ax.errorbar(mean, index, xerr=[[mean - lower], [upper - mean]], marker="o", linestyle="none", capsize=3.5, markersize=6, color=color)
    values.text(0, index, f"{mean:+.3f}  [{lower:+.3f}, {upper:+.3f}]", va="center", fontsize=10)
    csv_rows.append(
        dict(
            metric=row["metric"],
            n_pairs=row["n_pairs"],
            higher_is_better=row["higher_is_better"],
            mean_delta_sigma_raw=row["mean_delta_sigma"],
            oriented_mean_sigma=mean,
            oriented_ci95_lower_sigma=lower,
            oriented_ci95_upper_sigma=upper,
            noninferiority=row["noninferiority"],
        )
    )
ax.set_yticks(range(6), labels)
ax.set(xlim=(-0.62, 0.46), ylim=(5.55, -0.75), xlabel="Direction-adjusted difference / frozen HHHH seed sigma")
ax.set_xticks([-0.5, -0.25, 0, 0.25])
ax.grid(axis="x", alpha=0.18)
ax.text(-0.5, -0.53, "NI threshold", ha="center", fontsize=9, color="#a54638")
values.set(xlim=(0, 1), ylim=ax.get_ylim())
values.axis("off")
values.text(0, -0.53, "Mean [95% CI]", fontsize=10, fontweight="bold")
fig.suptitle("HHH_t vs HHH: six paired quality intervals (n=48)", fontsize=12, fontweight="bold")
output = HERE / "assets"
for suffix in ["png", "svg", "pdf"]:
    fig.savefig(output / f"frontier_full_ci.{suffix}", dpi=300)
plt.close(fig)
with (output / "frontier_full_ci.csv").open("w", newline="") as stream:
    writer = csv.DictWriter(stream, fieldnames=list(csv_rows[0]))
    writer.writeheader()
    writer.writerows(csv_rows)
(output / "frontier_full_ci_config.json").write_text(
    json.dumps(
        dict(
            source=str(SOURCE.relative_to(HERE.parent)),
            candidate="HHH_t",
            reference="HHH",
            scope="all 48 frozen prompt-seed pairs",
            bootstrap_resamples=10000,
            interval="paired 95% bootstrap CI; same-prompt seeds not asserted independent",
            orientation="positive is better; negate LUFS absolute-deviation delta and reverse its CI",
            ni_threshold_sigma=-0.5,
            figure_inches=[9, 4.2],
            png_dpi=300,
            font="DejaVu Serif (local substitute)",
            matplotlib_version=matplotlib.__version__,
        ),
        ensure_ascii=False,
        indent=2,
    )
    + "\n"
)
print("Exported six actual direction-adjusted intervals as CSV, PNG, SVG and PDF")
