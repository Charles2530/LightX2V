"""Build the Chinese report after all paired and fixed-cache checks complete."""

import json
from datetime import datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from data import read, root
from tables import full_metrics, paired, residual_bands, table

base = Path(__file__).parent


def render(local=False):
    text = (base / "findings.txt").read_text()
    text = text.replace("@@bands", residual_bands())
    summaries = read(root / "summary.csv")
    labels = ("A", "A2", "W", "CAB", "Last")
    curve = [[n] + [f"{float(next(r for r in summaries if int(r['steps']) == n and r['method'] == m)['G']):.6f}" for m in labels] for n in (4, 6, 8, 10, 12, 14)]
    text = text.replace("@@curve", table(["N", "Euler", "Phys-AB2", "W-SI+PL", "CAB-2", "SI + Pure Last"], curve))
    text = text.replace("@@paired", paired())
    text = text.replace("@@allmetrics", "\n\n".join(f"### {n} 步的误差与解码指标\n\n" + full_metrics(n) for n in (4, 6, 8, 10, 12, 14)))
    rows = read(root / "weights.csv")
    cap = []
    for n in (4, 6, 8, 10, 12, 14):
        z = next(r for r in rows if int(r["steps"]) == n and r["modality"] == "video" and int(r["k"]) == n - 1)
        e = next(r for r in read(root / "paired.csv") if int(r["steps"]) == n and r["vs"] == "PhysLast" and r["metric"] == "G")
        cap.append([n, f"{float(z['physical_last']):.4f}", f"{float(z['weight']):.4f}", f"{float(e['mean']):+.2f}%", f"[{float(e['lo']):+.2f}, {float(e['hi']):+.2f}]%", f"{e['wins']} / {e['ties']}"])
    text = text.replace("@@cap", table(["N", "物理末步 w", "Pure 末步 w", "G 变化", "95% 区间", "胜 / 平"], cap))
    cache = [r for n in (8, 14) for r in json.loads((root / f"cache{n}-results.json").read_text())]
    assert len(cache) == 4
    text = text.replace("@@cache", table(["提示与步数", "视频逐元素一致", "音频逐元素一致", "最大绝对差"], [[r["key"], str(r["equal"][0]), str(r["equal"][1]), str(max(r["max_abs"]))] for r in cache]))
    selected = json.loads((root / "clips.json").read_text())
    pieces = []
    for seed, n in selected:
        row = next(r for r in read(root / "samples.csv") if int(r["seed"]) == seed and int(r["steps"]) == n and r["method"] == "Last")
        key = f"{row['name']}_{seed}_n{n}"
        pieces.append(("" if local else "!") + f"[{key}]({key}.mp4)")
    text = text.replace("@@clips", "\n\n".join(pieces))
    if local:
        text += "\n\n### CAB-2 公式与源实现\n\n" + (base / "cab-protocol.txt").read_text().split("\n", 1)[1]
        text += "\n\n[逐样本指标](samples.csv) · [全部配对效应](effects.csv) · [主方案配对区间](paired.csv) · [空间频带明细](band_effects.csv) · [实际调用](trajectories.csv) · [复现入口](../../bench/p0/README.md)\n"
    assert "@@" not in text and text.count("$$") % 2 == 0
    return text


if __name__ == "__main__":
    stamp = datetime.now(ZoneInfo("Asia/Shanghai")).strftime("%m%d-%H%M")
    for label, local in [("H3-P0闭环实验", True), ("飞书P0闭环实验", False)]:
        (root / f"{label}-{stamp}.md").write_text(render(local))
    print(stamp)
