"""Render the complete cross-budget tables and paired comparisons from CSV."""

from data import read, root

NAMES = {"A": "Euler", "A2": "Phys-AB2", "Last": "SI + Pure Last", "PhysLast": "SI + Phys Last", "W": "W-SI+PL", "CAB": "CAB-2", "SI": "SI", "DPM": "DPM-2M", "Ref": "200 Ref"}


def table(headers, rows):
    assert all(len(r) == len(headers) for r in rows)
    return "\n".join("| " + " | ".join(map(str, r)) + " |" for r in [headers, ["---"] * len(headers), *rows])


def aggregate(n, metric):
    rows = read(root / "summary.csv")
    labels = ("A", "A2", "W", "CAB", "Last", "PhysLast")
    return table(["N"] + [NAMES[m] for m in labels], [[k] + [f"{float(next(r for r in rows if int(r['steps']) == k and r['method'] == m)[metric]):.6f}" for m in labels] for k in n])


def paired(metric="G"):
    rows = [r for r in read(root / "paired.csv") if r["metric"] == metric]
    return table(
        ["N", "SI + Pure Last 对照", "变化", "配对 95% 区间", "胜 / 平", "中位变化"],
        [[r["steps"], NAMES[r["vs"]], f"{float(r['mean']):+.2f}%", f"[{float(r['lo']):+.2f}%, {float(r['hi']):+.2f}%]", f"{r['wins']} / {r['ties']}", f"{float(r['median']):+.2f}%"] for r in rows],
    )


def full_metrics(n):
    rows = [r for r in read(root / "summary.csv") if int(r["steps"]) == n]

    def part(fields, headers, formats):
        return table(["方法"] + headers, [[NAMES[r["method"]]] + [format(float(r[k]), f) for k, f in zip(fields, formats)] for r in rows])

    return "\n\n".join(
        [
            part(["G", "video_mse", "audio_mse", "edge", "abs_log_edge"], ["G ↓", "视频 MSE ↓", "音频 MSE ↓", "锐度", "锐度误差 ↓"], [".6f"] * 3 + [".1f", ".4f"]),
            part(["clip", "clap", "v_d2", "a_d2", "sync_gap"], ["CLIP", "CLAP", "视频 d² ↓", "音频 d² ↓", "同步差"], [".4f"] * 5),
        ]
    )


def residual_bands():
    rows = [r for r in read(root / "paired.csv") if r["vs"] == "W" and r["metric"] in ("G", "video_mse", "audio_mse", "video_low", "video_high")]
    fields = ("G", "video_mse", "video_low", "video_high", "audio_mse")
    return table(
        ["N", "G", "视频 MSE", "空间块均值 MSE", "空间块残差 MSE", "音频 MSE"],
        [[n] + [f"{float(next(r for r in rows if int(r['steps']) == n and r['metric'] == k)['mean']):+.2f}%" for k in fields] for n in (4, 6, 8, 10, 12, 14)],
    )


if __name__ == "__main__":
    print(aggregate((4, 6, 8, 10, 12, 14), "G"))
    print(paired())
    print(residual_bands())
