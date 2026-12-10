"""Allow one additional slow-tier full-set candidate using a fixed screen rule."""

import json
from pathlib import Path

S = Path(__file__).parent
base_name = json.loads((S / "ablation_base.json").read_text())["variant"]
base = json.loads((S / "screen_report/paired_summary.json").read_text())[base_name]
summary = json.loads((S / "ablations_report/paired_summary.json").read_text())
expected = [base_name + "_" + x for x in ["BUMP005", "BUMP010", "BLUR", "FULLCOND"]]
if any(summary.get(k, {}).get("n") != 7 for k in expected):
    raise RuntimeError("Four complete video ablations required before selection")
metrics = ["subject_consistency", "background_consistency", "musiq", "aesthetic", "first_psnr_db", "last_psnr_db", "first_lpips_256x448", "last_lpips_256x448"]


def rank(row):
    values = []
    for metric in metrics:
        value = row["paired_vs_hhhh"][metric].get("delta_sigma")
        if value is not None:
            values.append(value * (-1 if "lpips" in metric else 1))
    return sum(v < -0.5 for v in values), sum(max(0, -v) for v in values)


base_rank = rank(base)
items = []
for name in expected:
    row = summary[name]
    score = rank(row)
    improved = score[0] < base_rank[0] or score[0] == base_rank[0] and score[1] <= 0.8 * base_rank[1]
    audio_ok = row["abs_lufs_delta_mean"] <= base["abs_lufs_delta_mean"] + 2.3401295
    rival = json.loads((S / "screen_report/paired_summary.json").read_text())["HHH"]
    speed_ok = row["mean_wall_s"] <= rival["mean_wall_s"]
    items.append(
        {
            "variant": name,
            "negative_metric_count": score[0],
            "negative_sigma_sum": score[1],
            "eligible_exploratory_addition": improved and audio_ok and speed_ok,
            "mean_wall_s": row["mean_wall_s"],
            "audio_abs_delta": row["abs_lufs_delta_mean"],
        }
    )
items.sort(key=lambda x: (x["negative_metric_count"], x["negative_sigma_sum"], x["mean_wall_s"]))
selected = next((x["variant"] for x in items if x["eligible_exploratory_addition"]), None)
result = {
    "n_prompt_seed_pairs": 7,
    "base": base_name,
    "base_rank": base_rank,
    "candidates": items,
    "added_to_full": selected,
    "rule_fixed_before_ablation_completion": "Fewer metrics below -0.5sigma, or >=20% smaller sum of negative sigma departures with same count; LUFS absolute departure no more than baseline+0.5sigma; request no slower than HHH. At most one extra slow-tier candidate. Exploratory only, not quality approval.",
}
(S / "ablation_selection.json").write_text(json.dumps(result, indent=2) + "\n")
if selected:
    selection = json.loads((S / "selection.json").read_text())
    selection["selected_for_full"] = [x for x in selection["selected_for_full"] if x not in expected]
    selection["selected_for_full"].insert(1, selected)
    selection["additional_ablation_candidate"] = selected
    (S / "selection.json").write_text(json.dumps(selection, indent=2) + "\n")
    definitions = json.loads((S / "variants.json").read_text())
    definitions[selected] = json.loads((S / "ablations.json").read_text())[selected]
    (S / "full_variants.json").write_text(json.dumps(definitions, indent=2) + "\n")
if not selected:
    (S / "full_variants.json").write_text((S / "variants.json").read_text())
s = "# 视频单项消融的全集补选\n\n单卡RTX5090，n=7 prompt×seed0，探索性补选，资源见原始表，不作质量审批。规则在四项消融指标齐全前固定：优先减少劣于-0.5σ的指标数，或相同计数下负向σ差之和至少减少20%；LUFS偏离不增加超过0.5σ，请求不慢于HHH。最多补一个慢档候选。\n\n| 候选 | 负向指标数 | 负向σ差总和 | 请求均值 / s | 满足补选规则 |\n|---|---:|---:|---:|---|\n"
for row in items:
    s += f"| {row['variant']} | {row['negative_metric_count']} | {row['negative_sigma_sum']:.3f} | {row['mean_wall_s']:.3f} | {row['eligible_exploratory_addition']} |\n"
s += "\n全集补选：" + (selected or "没有候选满足此规则，保留原始慢/快两档") + "。无论是否入选，所有结果保留；不能把该筛选认作等质门槛通过。\n"
(S / "ablation_selection.md").write_text(s)
print("ADDITIONAL_FULL", selected)
