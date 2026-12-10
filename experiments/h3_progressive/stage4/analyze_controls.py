"""Apply preregistered low-signal gate and make sweep plots from actual pairs."""

import argparse
import importlib.util
import json
from pathlib import Path

import numpy as np

WORK = Path(__file__).resolve().parents[1]
S = WORK / "stage4"
spec = importlib.util.spec_from_file_location("stage_report", WORK / "stage3/report.py")
report = importlib.util.module_from_spec(spec)
spec.loader.exec_module(report)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    definitions = json.loads((S / "variants.json").read_text())
    data = {}
    for name in definitions:
        values = report.records(S / "ctrl" / name, S / "ctrl_eval" / name)
        if len(values) == 7:
            data[name] = values
    noise = json.loads((WORK / "stage1/noise_floor.json").read_text())
    sigma = {r["metric"]: r["pooled_within_prompt_seed_std"] for r in noise["metrics"]}
    allstats = []
    for name, reference in [
        ("CTRL_SUFFIX", "BUMP_MATCH"),
        ("CTRL_ZERO", "BUMP_MATCH"),
        ("SIGNAL_ZERO", "BUMP_MATCH"),
        ("CTRL_SUFFIX", "HH"),
        ("MOTION_ONLY2", "BUMP_MATCH"),
        ("MOTION_ONLY4", "BUMP_MATCH"),
    ]:
        if name not in data or reference not in data:
            continue
        for metric, direction in report.DIRECTION.items():
            stat = report.paired.paired_summary(data[reference], data[name], metric, direction > 0)
            if stat.get("n_pairs") and sigma.get(metric):
                ci = stat["ci95"] if direction > 0 else [-stat["ci95"][1], -stat["ci95"][0]]
                stat["noninferiority"] = ci[0] >= -0.5 * sigma[metric]
                stat["oriented_ci_sigma"] = [x / sigma[metric] for x in ci]
            allstats.append({"candidate": name, "reference": reference, **stat})
    (S / "control_comparisons.json").write_text(json.dumps(allstats, ensure_ascii=False, indent=2) + "\n")
    sweep = ["SIGMA900", "SIGMA930", "SIGMA946", "SIGMA970", "SIGMA990"]
    available = all(n in data for n in sweep)
    monotonic = {}
    if available:
        for metric in ["subject_consistency", "background_consistency", "musiq", "lpips_deviation_from_same_seed_hhhh"]:
            means = np.array([np.mean([r[metric] for r in data[name]]) for name in sweep])
            tolerance = 0.1 * sigma[metric] if sigma.get(metric) else 1e-4
            oriented = np.diff(means) * (-1 if metric.startswith("lpips") else 1)
            monotonic[metric] = {"values": means.tolist(), "tolerance": tolerance, "monotonic_with_tolerance": bool(np.all(oriented >= -tolerance))}
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(2, 2, figsize=(10, 7), layout="constrained")
        xs = [0.90, 0.93, 0.946, 0.97, 0.99]
        for axis, (metric, stat) in zip(axes.flat, monotonic.items()):
            matrix = np.array([[r[metric] for r in data[name]] for name in sweep])
            axis.errorbar(xs, matrix.mean(1), yerr=matrix.std(1, ddof=1) / np.sqrt(7), marker="o", capsize=3)
            axis.set_title(metric)
            axis.set_xlabel("actual lift video sigma")
            axis.grid(alpha=0.25)
        fig.suptitle("P1/face/text/I2AV/FL2AV subset: 7 prompts x seed 0, single RTX5090\nmean +/- SE for display; paired bootstrap in JSON, not a quality verdict", fontsize=10)
        fig.savefig(S / "bump_sweep.png", dpi=180)
        plt.close(fig)
    tests = [r for r in allstats if r["candidate"] == "CTRL_SUFFIX" and r["reference"] == "BUMP_MATCH" and r["metric"] in ["subject_consistency", "background_consistency"]]
    noninferior = len(tests) == 2 and all(r.get("noninferiority", False) for r in tests)
    gate = available and noninferior and all(r["monotonic_with_tolerance"] for r in monotonic.values())
    result = {
        "n_prompt_seed_pairs": 7,
        "complete_variants": list(data),
        "suffix_noninferior_both_consistency": noninferior,
        "sigma_sweep_complete": available,
        "monotonic": monotonic,
        "subset_no_positive_signal_gate": gate,
        "full_confirmation_required": gate,
        "full_confirmation_complete": False,
        "interpretation": "Subset control has noise and audio initialization differences. Signal-zero preserves low audio but still has joint-response changes. No subset result alone authorizes training or route closure.",
    }
    (S / "control_gate.json").write_text(json.dumps(result, indent=2) + "\n")
    text = "# 低网格信号分离对照\n\n单卡RTX5090，n=7prompt×seed0；各配置完整预热后测量，前后边界查询，不是连续独占。控制的初始化/audio混杂、0.97/0.99向上重噪以及预先判据见preregister.md。\n\n| 配置 | n | 请求均值 / 秒 | DiT均值 / 秒 | 边界通过 |\n|---|---:|---:|---:|---|\n"
    for name, rows in data.items():
        text += f"| {name} | 7 | {np.mean([r['wall_s'] for r in rows]):.3f} | {np.mean([r['dit_s'] for r in rows]):.3f} | {sum(r['boundary_pass'] for r in rows)}/7 |\n"
    text += "\n| 候选 | 对手 | 指标 | n | 平均差 | 95%CI | 非劣 |\n|---|---|---|---:|---:|---|---|\n"
    for r in allstats:
        if not r.get("n_pairs"):
            continue
        text += f"| {r['candidate']} | {r['reference']} | {r['metric']} | {r['n_pairs']} | {r['mean_delta_candidate_minus_baseline']:.6f} | [{r['ci95'][0]:.6f},{r['ci95'][1]:.6f}] | {r.get('noninferiority', '未定义')} |\n"
    text += "\n预先固定的子集门为：CTRL_SUFFIX主体/背景非劣且扫描四项方向单调；当前门=" + str(gate) + "。全集确认=" + str(False) + "。条件不满足不事后改变容差或从部分指标挑出“低网格无价值”。\n"
    (S / "controls.md").write_text(text)
    if not args.partial and len(data) != len(definitions):
        raise RuntimeError("Control evaluation incomplete")
    print("CONTROL_GATE", gate, "variants", len(data), "monotonic", monotonic)


if __name__ == "__main__":
    main()
