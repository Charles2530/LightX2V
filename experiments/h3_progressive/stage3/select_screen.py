"""Transparent exploratory shortlist; no automatic quality approval."""

import json
from pathlib import Path

S = Path(__file__).parent
summary = json.loads((S / "screen_report/paired_summary.json").read_text())
expected = ["LLHH050", "LLHH050FRESH", "LLLH050", "L0375L050HH", "LLHH0375", "HHH", "HH"]
if any(summary.get(k, {}).get("n") != 7 for k in expected):
    raise RuntimeError("Need all seven complete candidate subsets before selection")
# Selection is lexicographic: minimize directions worse than -0.5 seed sigma,
# then mean negative standardized departure; final tie-breaker is latency.
# No composite learned quality score and no claim of a confirmatory split.
metrics = ["subject_consistency", "background_consistency", "musiq", "aesthetic", "first_psnr_db", "last_psnr_db", "first_lpips_256x448", "last_lpips_256x448"]
direction = {"first_lpips_256x448": -1, "last_lpips_256x448": -1}
ranks = []
for name in ["LLHH050", "LLHH050FRESH", "L0375L050HH", "LLHH0375"]:
    row = summary[name]
    deltas = []
    for metric in metrics:
        stat = row["paired_vs_hhhh"][metric]
        if stat.get("delta_sigma") is not None:
            deltas.append(stat["delta_sigma"] * direction.get(metric, 1))
    ranks.append(
        {
            "variant": name,
            "inferior_metric_count": sum(x < -0.5 for x in deltas),
            "negative_sigma_sum": sum(max(0, -x) for x in deltas),
            "latency_s": row["mean_wall_s"],
            "mean_abs_lufs_delta": row["abs_lufs_delta_mean"],
        }
    )
ranks.sort(key=lambda r: (r["inferior_metric_count"], r["negative_sigma_sum"], r["latency_s"]))
chosen = [ranks[0]["variant"], "LLLH050", "HHH", "HH"]
result = {
    "n_prompt_seed_pairs": 7,
    "hardware": "single RTX5090; other card idle",
    "resource": {k: summary[k]["boundary_pass"] for k in expected},
    "selected_for_full": chosen,
    "slow_tier_ranking": ranks,
    "fast_tier": "LLLH050 is the only screened progressive configuration faster than HH by the stage1 estimate; remains unapproved",
    "rule": "Exploratory lexicographic metric screening, no quality pass. Full set reuses screen cases; selection bias disclosed.",
    "not_selected": {r["variant"]: "Less favorable standardized multi-metric departure in this subset; not a universal rejection" for r in ranks[1:]},
}
(S / "selection.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
s = (
    "# 子集筛选与全集入选\n\n单卡RTX5090，n=7 prompt×seed0；各配置资源状态见selection.json，任何未通过边界检查的计时不得作为速度证据。只做探索性筛选，不作等质门槛结论。\n\n入选全集："
    + ", ".join(chosen)
    + "。每个速度档选1个渐进配置，加入HHH和HH。\n\n| 慢档候选 | 超过-0.5σ的负向指标数 | 负向σ差之和（仅筛选） | 请求均值 / 秒 |\n|---|---:|---:|---:|\n"
)
for r in ranks:
    s += f"| {r['variant']} | {r['inferior_metric_count']} | {r['negative_sigma_sum']:.3f} | {r['latency_s']:.3f} |\n"
s += "\n先按负向指标数、再按负向σ差之和、最后按速度排序。音频偏离独立列示，CLAP/DeSync缺失不被自动打分。其他候选只是本子集相对较差，淘汰理由不外推为普遍结论。全集重用筛选样本，CI带有选择影响；最终还须用户GSB回收。\n"
(S / "selection.md").write_text(s)
print("FULL_SHORTLIST", chosen)
