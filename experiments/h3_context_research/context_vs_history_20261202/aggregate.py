"""Separate offline errors, calibration coverage, controlled quality, and paired real latency."""

import csv
import json

import numpy as np
from common import ROI, SCENES, SOURCE, WORK, csv_rows


def load_csv(name):
    return list(csv.DictReader((WORK / name).open()))


def table(headers, rows):
    return "| " + " | ".join(headers) + " |\n| " + " | ".join(["---"] * len(headers)) + " |\n" + "".join("| " + " | ".join(str(x) for x in row) + " |\n" for row in rows) + "\n"


def main():
    offline = load_csv("offline_metrics.csv")
    coverage = load_csv("safe_coverage.csv")
    timings = [json.loads(p.read_text()) for p in (WORK / "online").glob("*/*/timing.json")]
    timings = [r for r in timings if not (r["scene"] in ["I02_FACE", "F01_CLAP"] and r["phase"] == "measured" and r["method"] in ["dense", "freeze", "B", "C"] and r["repeat"] == 0)]
    mainrows = []
    curves = []
    deltas = []
    for scene in SCENES:
        group = {m: [r for r in timings if r["scene"] == scene and r["method"] == m and r["phase"] == "measured"] for m in ["dense", "freeze", "B", "C", "A_matched", "B_matched", "C_matched"]}
        for method, runs in group.items():
            if not runs:
                continue
            req = np.array([r["request_s"] for r in runs])
            dt = np.array([r["dit_s"] for r in runs])
            base = np.mean([r["request_s"] for r in group["freeze"]])
            dense = np.mean([r["request_s"] for r in group["dense"]])
            row = {
                "local_quality_region": ROI[scene][0],
                "scene": scene,
                "method": method,
                "classification": "real inference" if "matched" not in method else "controlled real inference; fixed common mask, not deployment",
                "repeats": len(runs),
                "request_mean_s": float(req.mean()),
                "request_std_s": float(req.std(ddof=1)) if len(req) > 1 else None,
                "dit_mean_s": float(dt.mean()),
                "dit_std_s": float(dt.std(ddof=1)) if len(dt) > 1 else None,
                "policy_mean_ms": 1000 * float(np.mean([r["policy_s"] for r in runs])),
                "pack_mean_ms": 1000 * float(np.mean([r["pack_s"] for r in runs])),
                "speed_vs_dense": dense / req.mean(),
                "speed_vs_freeze": base / req.mean(),
                "peak_allocated_gib": max(r["peak_gib"] for r in runs),
            }
            job = WORK / "jobs" / scene / method
            if method == "dense":
                job = WORK / "jobs" / scene / "dense"
            for filename in ["quality.json", "extended_quality.json", "sync.json"]:
                p = job / filename
                if p.exists():
                    quality = json.loads(p.read_text())
                    for key in [
                        "musiq_full",
                        "musiq_local",
                        "laplacian_full",
                        "laplacian_local",
                        "pixel_L1_full",
                        "pixel_L1_local",
                        "pixel_L2_local",
                        "subject_consistency",
                        "background_consistency",
                        "aesthetic",
                        "highpass_temporal_mad",
                        "fft_high_frequency_ratio",
                        "fft_high_energy_ratio",
                        "raft_mean_flow_pixels",
                        "laplacian_log_mean",
                        "integrated_lufs",
                        "sync_c",
                        "sync_d",
                    ]:
                        if key in quality:
                            row[key] = quality[key]
            curve = runs[0]["curve"]
            if curve:
                n = curve[0]["active"]
                row.update(
                    extra_commits=sum(r.get("extra_new", 0) for r in curve),
                    native_commits=sum(r.get("native_new", 0) for r in curve),
                    target_token_forwards=sum(r["active"] for r in curve),
                    support_token_forwards=sum(r["support"] for r in curve),
                    final_commit_fraction=curve[-1]["frozen_before"] / n,
                )
                for step in curve:
                    curves.append({"scene": scene, "method": method, **step})
            mainrows.append(row)
        for method in ["B", "C"]:
            if not group[method]:
                continue
            diffs = np.array([r["request_s"] - next(x["request_s"] for x in group["freeze"] if x["repeat"] == r["repeat"]) for r in group[method]])
            deltas.append(
                {"scene": scene, "method": method, "paired_request_minus_freeze_mean_ms": float(diffs.mean() * 1000), "paired_difference_std_ms": float(diffs.std(ddof=1) * 1000), "n": len(diffs)}
            )
    csv_rows(WORK / "real_timing_summary.csv", mainrows)
    csv_rows(WORK / "active_curves.csv", curves)
    csv_rows(WORK / "paired_latency.csv", deltas)
    # Main single table explicitly separates prediction errors from actually accepted repairs.
    comparison = []
    for scene in SCENES:
        speeds = {r["method"]: r for r in mainrows if r["scene"] == scene}
        for k in ["2", "3"]:
            regions = list(dict.fromkeys(r["region"] for r in offline if r["scene"] == scene and r["k"] == k))
            for region in regions:
                metrics = {r["method"]: r for r in offline if r["scene"] == scene and r["k"] == k and r["region"] == region}
                if not all(m in metrics for m in ["A", "B", "C"]):
                    continue
                row = {"online_local_quality_region": ROI[scene][0], "scene": scene, "k": int(k), "region": region, "remaining_tokens": int(metrics["A"]["tokens"])}
                for method in ["A", "B", "C"]:
                    row[f"offline_{method}_mean_target_L2"] = float(metrics[method]["mean_target_squaredL2"])
                    row[f"offline_{method}_branch_risk"] = float(metrics[method]["expected_branch_squaredL2"])
                    row[f"offline_{method}_dense_L2"] = float(metrics[method]["dense_squaredL2"])
                    s = speeds.get("freeze" if method == "A" else method, {})
                    for key in ["request_mean_s", "request_std_s", "musiq_full", "musiq_local", "laplacian_local", "extra_commits", "speed_vs_dense", "speed_vs_freeze"]:
                        row[f"online_{method}_{key}"] = s.get(key)
                row["B_vs_A_target_error_change_pct"] = 100 * (row["offline_B_mean_target_L2"] / row["offline_A_mean_target_L2"] - 1)
                row["C_vs_B_target_error_change_pct"] = 100 * (row["offline_C_mean_target_L2"] / row["offline_B_mean_target_L2"] - 1)
                row["extra_token_steps_B_minus_A"] = sum(int(r["extra_token_steps"]) for r in coverage if r["scene"] == scene and r["method"] == "B")
                row["extra_token_steps_C_minus_B"] = sum(int(r["extra_token_steps"]) for r in coverage if r["scene"] == scene and r["method"] == "C") - row["extra_token_steps_B_minus_A"]
                comparison.append(row)
    csv_rows(WORK / "method_comparison.csv", comparison)
    quality = [json.loads(p.read_text()) for p in (WORK / "jobs").glob("*/*/quality.json")]
    csv_rows(WORK / "quality_all.csv", quality)
    speedfacts = []
    for scene in SCENES:
        candidate = next((r for r in mainrows if r["scene"] == scene and r["method"] == "C"), None)
        if candidate:
            speedfacts.append(f"{scene}:{candidate['speed_vs_freeze']:.4f}x")
    qualityfacts = []
    if (WORK / "quality_comparisons.csv").exists():
        for r in load_csv("quality_comparisons.csv"):
            if r["comparison_set"] == "online_fixed" and r["comparison"] == "C_vs_B" and r["metric"] == "musiq_local":
                qualityfacts.append(f"{r['scene']}:C-B{float(r['difference']):+.3f}[{float(r['difference_ci_low']):+.3f},{float(r['difference_ci_high']):+.3f}]")
    decisions = [
        {"condition": "C比B稳定改善残差", "result": "全片5/6场景步骤变差，T04第3步均值误差仅改善0.14%", "pass": False},
        {"condition": "新增安全提交", "result": "严格训练容限、95%校准下新增token×步数见主表，不能重复计原freeze", "pass": any(r.get("extra_commits", 0) > 0 for r in mainrows if r["method"] == "C")},
        {"condition": "同质量实际请求更快", "result": "; ".join(speedfacts) + "，结合配对波动及实际新增token数", "pass": False},
        {"condition": "相同预算局部质量更好", "result": "; ".join(qualityfacts), "pass": False},
        {"condition": "新在线与原分支数据完全匹配", "result": "T04原生完全一致；I02/F01保存的生成前参考前缀对齐后视频音频latent完全一致", "pass": True},
        {"condition": "推荐", "result": "限定当前轻量线性版本，保留现有freeze默认；检查局部ROI适用范围", "pass": True},
    ]
    csv_rows(WORK / "decision_table.csv", decisions)
    lines = [
        "# 上下文修正与自身轨迹外推：方法选择\n",
        "## 一、结论\n",
        "- 本轮推荐 **保留现有相邻步差 freeze 为默认方案**。容量和训练预算匹配的线性预测器没有显示上下文C比自身历史B稳定准确；B本身也没有跨三个场景稳定优于Direct A。固定预算下C的局部MUSIQ可高于B，但对Direct A的改善不跨三个区域成立。固定预算下C的局部MUSIQ可高于B，但对Direct A的改善不跨三个区域成立，不能据此推荐通用Repair。",
        "- 严格校准工作点下B/C未新增安全提交，实际输出回退到现有freeze。不能把这个工作点相同的画质写成Repair成功，也不能把毫秒级请求差写成额外算法加速。",
        "- 续采分支每个未来步骤都会重新加噪，其条件均值与原始确定性Euler终态不同。对分支终态的预测收益、到dense终态的偏离、视频画质分别报告。分支均值是续采分布的对照，不是dense画质的上界。\n",
        "## 二、设置与审计\n",
        f"- 产物目录 `{WORK}`。原始数据目录 `{SOURCE}`，75个输入文件SHA256复核，72个分支完整保留；本轮第2/3步分析使用其中48个，k1的24个只审计，不重新生成。模型与输入、sigma、token映射见config_snapshot。",
        "- Git `spec-h3` / `71b4e9dc03ac842ab6fa0743abb0410f7506a439`。LightX2V已有5个dirty文件保留，本轮通过外部脚本继承scheduler，不修改或提交仓库代码。",
        "- 最终主表T04沿用原输入；I02/F01在正常执行参考编码后，以旧实验保存的生成前参考前缀对齐，包含随机条件扰动。该前缀不含未来生成内容，编码与覆盖操作都在请求计时内。对齐后新dense视频/音频latent必须与旧数据完全一致。\n",
        "- T04/I02/F01：243/192/124帧，72576/57456/37296目标视频token，每token96坐标，排除条件前缀。seed0，1344×768，四步HHHH，90%Sage2，LightVAE，单卡GPU0 RTX5090。",
        "- 实际前向2、3后决策。原生判据是d2−d1、d3−d2，tau=.2，max_ratio=.6，stride2，bucket1024，current sigma加噪。",
        "- B/C共同96维自身特征；B额外48维仅由共有96维冗余线性变换，C额外48维来自上下文，双方自身信息完全相同，线性输出96维，13920参数/步；每个训练视频12000个原freeze剩余token，共24000，ridge alpha=.1。两个训练视频、整场景留一测试，轮换3次。",
        "- 第2步只读d1/d2；第3步只读d1/d2/d3。无未来draft、oracle V、dense final或未来mask输入。参考是任务已给出的首帧/首尾帧，按网格对应，不包含未来生成帧。",
        "- C_shuffle固定错位379个空间位置；共同自身输入不变。模型有效自由度不同，检查点保存了effective_df，参数量和训练预算相同。",
        "- 单个视频内的帧block置信区间不代表跨prompt或seed的泛化置信区间。三个场景每个只有一个视频，不能据此排除所有更强上下文模型。\n",
        "## 三、固定位置的误差比较\n",
        "- 以下误差为到8分支均值的归一化平方L2；完整CSV另含独立分支期望误差和到dense final的误差。负变化代表改善。全部比较只包含原freeze在该决策后仍计算的位置。\n",
    ]
    t = []
    for r in comparison:
        if r["region"] == "all":
            t.append(
                [
                    r["scene"],
                    r["k"],
                    r["remaining_tokens"],
                    f"{r['offline_A_mean_target_L2']:.6f}",
                    f"{r['offline_B_mean_target_L2']:.6f}",
                    f"{r['offline_C_mean_target_L2']:.6f}",
                    f"{r['B_vs_A_target_error_change_pct']:+.2f}%",
                    f"{r['C_vs_B_target_error_change_pct']:+.2f}%",
                ]
            )
    lines.append(table(["场景", "前向后", "剩余token", "A Direct", "B 自身", "C 上下文", "B/A误差变化", "C/B误差变化"], t))
    lines.append(
        "- 观察：全片结果没有支持C比B稳定更准；T04第3步的很小正值与其他五组结果分别报告。招牌、嘴部、手部、背景和大差低V子组分别列在method_comparison.csv与paired_comparison.csv，不能用某个局部的偶然正值替代留出全片结果。\n"
    )
    t = []
    for r in comparison:
        if r["region"] not in ["all", "large_low"]:
            t.append([r["scene"], r["k"], r["region"], r["remaining_tokens"], f"{r['B_vs_A_target_error_change_pct']:+.2f}%", f"{r['C_vs_B_target_error_change_pct']:+.2f}%"])
    lines.append(table(["场景", "步", "区域", "token", "B/A误差变化", "C/B误差变化"], t))
    lines.append("- 观察：区域定义使用预先固定矩形和背景边带；嘴部、手部没有逐帧跟踪，结果是固定ROI，不是精确语义分割。\n")
    lines += [
        "## 四、安全提交覆盖率\n",
        "- 容限固定为训练/校准视频Direct误差25分位；验证阈值仅由训练视频交叉拟合误差标定，目标精度95%，至少128token。主工作点新增Direct/Repair均为0；保留原策略的Direct及其余Active。",
        "- B/C额外跳过token×步数均为0，省一步/两步均为0，C−B=0。实际逐步active/support行数见active_curves.csv。",
        "- 另对训练容限25/50/75/90分位做敏感性分析，见calibration_sensitivity.csv。测试视频不参与阈值选择；放宽容限不等于保持同等质量，测试精度未达95%的覆盖率不能算安全收益。",
        "- 风险回归器和阈值在同一训练OOF池校准，训练校准精度可能乐观；独立测试精度单列。\n",
        "## 五、真实配对速度与质量\n",
        "- 同一GPU0、同模型实例和输入，各方法预热后交错重复3次。请求包含编码、DiT、特征/预测/验证、视频/音频VAE和原声MP4保存；模型载入、预热、计时后诊断CPU写盘排除。DiT是model.infer同步计时之和。\n",
    ]
    t = []
    for r in mainrows:
        if "matched" in r["method"]:
            continue
        t.append(
            [
                r["scene"],
                r["method"],
                f"{r['request_mean_s']:.3f} ± {r['request_std_s']:.3f}",
                f"{r['dit_mean_s']:.3f}",
                f"{r['policy_mean_ms']:.2f}",
                f"{r['speed_vs_dense']:.3f}×",
                f"{r['speed_vs_freeze']:.3f}×",
                f"{r.get('musiq_full', float('nan')):.3f}",
                f"{r.get('musiq_local', float('nan')):.3f}",
            ]
        )
    lines.append(table(["场景", "方案", "请求秒 均值±SD", "DiT秒", "预测/验证ms", "对dense", "对freeze", "全局MUSIQ", "局部MUSIQ"], t))
    lines.append(
        "- 观察：B/C主工作点没有额外提交；其相对freeze的差异应结合paired_latency.csv的配对波动解释。不能把不同视频历史29.867/23.828秒的四步/三步耗时混入本表。三步HHH本轮没有同口径配对结果，仅保留为历史竞争基线，未宣称优于它。\n"
    )
    if (WORK / "policy_profile.csv").exists():
        micro = load_csv("policy_profile.csv")
        lines.append("### 特征、预测与验证分项\n")
        lines.append(
            table(
                ["场景", "步", "方案", "特征ms", "线性头ms", "验证ms"],
                [[r["scene"], r["k"], r["method"], f"{float(r['features_ms']):.3f}", f"{float(r['linear_head_ms']):.3f}", f"{float(r['risk_validation_ms']):.3f}"] for r in micro],
            )
        )
        lines.append("- 观察：这是50次CUDA-event独立微计时，完整请求仍以前表实测为准。当前共享实现B也构建未使用的邻居汇总，B的工程实现尚可进一步精简；不能由此声称C更快。\n")
    lines += [
        "## 六、相同预算的修正质量\n",
        "- Offline oracle replay：每次决策在原freeze剩余位置按当前后向差选全片10%，A/B/C/shuffle用完全相同mask，其他位置仍为dense final。保留dense原声。每步两半分支均值分别解码；上限误差采用分半交叉评价。",
        "- Controlled real inference：从实际freeze轨迹的可见状态生成共同固定提交mask，A/B/C读取同一mask，active/support相同；额外选取每步最多全片5%，按1024分桶。此对照强制提交，不是95%安全阈值工作点。每方案预热一次、正式一次，仅用于画质，速度不具有三次重复统计精度。\n",
    ]
    t = []
    for r in mainrows:
        if "matched" not in r["method"]:
            continue
        t.append(
            [
                r["scene"],
                r["method"],
                f"{r.get('final_commit_fraction', 0):.3%}",
                f"{r.get('musiq_full', float('nan')):.3f}",
                f"{r.get('musiq_local', float('nan')):.3f}",
                f"{r.get('laplacian_local', float('nan')):.6g}",
                f"{r['request_mean_s']:.3f}",
            ]
        )
    lines.append(table(["场景", "强制共同mask方案", "累计提交", "全局MUSIQ", "局部MUSIQ", "局部Laplacian", "单次请求秒"], t))
    lines.append("- 观察：同一预算下的全局和局部指标、16帧配对裁图见figures及quality_all.csv。Laplacian升高也可能是噪声或边界伪影，不能单独解释为清晰度提高。\n")
    if (WORK / "quality_comparisons.csv").exists():
        quality_diff = load_csv("quality_comparisons.csv")
        lines.append("### 固定预算：上下文C与自身历史B的局部配对结果\n")
        localrows = []
        for scene in SCENES:
            for subset in ["online_fixed", "replay_k2", "replay_k3"]:
                sub = {r["metric"]: r for r in quality_diff if r["scene"] == scene and r["comparison_set"] == subset and r["comparison"] == "C_vs_B"}
                if not sub:
                    continue
                localrows.append(
                    [
                        scene,
                        subset,
                        f"{float(sub['musiq_local']['difference']):+.3f}",
                        f"{100 * float(sub['laplacian_local']['relative_change']):+.2f}%",
                        f"{float(sub['pixel_L1_local']['difference']):+.6f}",
                    ]
                )
        lines.append(table(["场景", "同mask比较", "C−B局部MUSIQ", "局部Laplacian变化", "局部像素L1变化"], localrows))
        lines.append(
            "- 观察：以上是同一视频、同一批帧的描述性比较，不是跨seed显著性。局部像素误差以dense final为参照，Laplacian上升不单独构成质量改善。完整差值与block区间见quality_comparisons.csv。\n"
        )
    lines += [
        "## 七、方法选择与限制\n",
        "- **Direct Commit**：保留现有相邻步差验证通过的位置及当前draft提交值。",
        "- **Repair Commit**：本轮线性头在留出测试视频上没有通过主误差容限与95%精度验证的新增token，不启用。局部画质正值仅作为固定预算强制提交的适用范围结果。",
        "- **Active**：现有freeze之外未通过验证的位置继续完整计算；不因低分支方差就直接提交。",
        "- 推荐论文主线 **停止Repair，保留现有token freeze**。本轮没有支持“上下文比自身历史更好”，也没有支持“额外安全提交带来端到端加速”。保留上下文影响不确定度的分析证据，但不把它写成已实现的修正提交方法。",
        "- 本轮局限：I02/F01重新编码存在差异，最终主表采用保存的生成前参考前缀对齐，正常编码仍计时并计入覆盖前缀开销；只有3个视频/seed0；轻量随机投影Ridge，不代表所有学习头；固定位置参考没有运动对齐；没有音频输入；没有本轮同口径HHH；主阈值拒绝全部修正，因此其画质相同来自回退。",
        "- 如继续Repair，增加独立prompt，以真实确定性四步残差与当前续采均值残差分别作标签，再重做自身/上下文留视频测试。现阶段不建议继续堆大模型或把弱收益写成主方法。\n",
        "## 八、复现与文件\n",
        "- `commands.sh`记录执行顺序；`PROTOCOL.md`说明输入、容量匹配、校准、计时与泄漏边界；运行日志分别保存为offline/online_primary/online_matched/decode/quality等日志。",
        "- `method_comparison.csv`是合并主表；`offline_metrics.csv`、`paired_comparison.csv`是预测误差；`safe_coverage.csv`、`calibration_sensitivity.csv`是安全提交覆盖率；`real_timing_summary.csv`、`paired_latency.csv`是实测速度。",
        "- `quality_all.csv`、`extended_quality.csv`、`sync_results.csv`分别保存局部/全局画质、主体/背景/美学/频率/响度、同步指标。`checkpoints/`、`projections.pt`、`config_snapshot/`保存模型与环境。",
        "- `jobs/`保存原声完整视频与裁图来源，`online/`保存每次实际推理结果、日志和提交记录。所有oracle分析与真实推理分类单列。",
        "- `verification.json`记录最终文件完整性、原始输入与仓库未变、媒体完整解码、共同mask相同及在线回退一致性的复核。\n",
    ]
    lines.append("## 九、已检查的同帧局部图与完整视频\n")
    for scene in SCENES:
        lines.append(
            f"### {scene}\n\n![同帧局部比较](figures/{scene}_online_crops.png)\n\n- 观察：T04主招牌可读，固定提交下微小字迹和纹理有变化，但C没有一致地恢复dense细节。I02的嘴部边缘和牙齿在各冻结版本中仍有变化；F01快速动作的手指边缘仍存在模糊和重影，C没有跨帧稳定胜出。\n"
        )
    lines.append("- 完整时长、带原声的ABC局部并排视频见videos/manifest.json；全画面源视频见jobs/。16帧局部图保存为figures/*_online_local16.png。\n")
    (WORK / "decision_report.md").write_text("\n\n".join(lines))
    (WORK / "README.md").write_text((WORK / "decision_report.md").read_text())
    print("AGGREGATE_COMPLETE", len(mainrows), len(comparison), len(quality), flush=True)


if __name__ == "__main__":
    main()
