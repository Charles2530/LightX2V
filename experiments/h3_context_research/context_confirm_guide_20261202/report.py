"""Report actual measurements with qualified claims, fixed protocol and explicit missing checks."""

import csv
import datetime
import json

import numpy as np
from common import SPLITS, WORK, write


def read(name):
    p = WORK / name
    return list(csv.DictReader(p.open())) if p.exists() else []


def table(headers, rows):
    return "| " + " | ".join(headers) + " |\n| " + " | ".join(["---"] * len(headers)) + " |\n" + "".join("| " + " | ".join(str(x) for x in r) + " |\n" for r in rows) + "\n"


def fmt(v, p=3):
    return f"{float(v):.{p}f}" if v not in ["", None] else "未测"


def mean(rs, key):
    vs = [float(r[key]) for r in rs if r.get(key) not in ["", None]]
    return float(np.mean(vs)) if vs else None


def main():
    params = json.loads((WORK / "frozen_parameters.json").read_text())
    main = read("main_table.csv")
    per = read("per_prompt_results.csv")
    coverage = read("test_coverage.csv")
    effects = read("closed_draft_effect.csv")
    candidates = read("test_candidate_metrics.csv")
    pilot = read("pilot_metrics.csv")
    quality = read("quality_all.csv")
    verification = json.loads((WORK / "verification.json").read_text()) if (WORK / "verification.json").exists() else {}
    m = {r["method"]: r for r in main if r["point"] == "1"}
    names = ["dense", "HHH", "freeze", "first", "guide", "joint"]
    cnames = {"dense": "正常四步", "HHH": "三步 HHH", "freeze": "现有 freeze", "first": "freeze＋第一步参考修正", "guide": "freeze＋后续可信引导", "joint": "两方法联合", "verify": "仅追加验证器诊断"}
    rows = []
    for name in names + ["verify"]:
        if name not in m:
            continue
        r = m[name]
        ef = [x for x in effects if x["method"] == name and x["point"] == "1" and x["region"] == "all" and x["baseline"] == ("first" if name == "joint" else "verify")]
        first = 100 * float(r.get("first_safe_background_nonanchor_fraction_full") or 0)
        actualfirst = 100 * float(r.get("first_committed_fraction", 0))
        net = 100 * mean(ef, "net_fraction_full") if ef else None
        qualitystr = (
            "MUSIQ "
            + fmt(r.get("musiq_full"))
            + "（Δ "
            + fmt(r.get("musiq_full_delta_vs_dense"))
            + "）；局部 "
            + fmt(r.get("musiq_local"))
            + "；Laplacian Δ "
            + fmt(r.get("laplacian_full_relative_pct"), 2)
            + "%"
        )
        rows.append(
            [
                cnames[name],
                fmt(first) + "%（实际 " + fmt(actualfirst) + "%）",
                (fmt(net) + "%") if net is not None else "不适用",
                qualitystr,
                fmt(r["request_mean_s"]) + " ± " + fmt(r.get("request_repeat_sd_mean_s")),
                "策略 " + fmt(r.get("policy_mean_ms"), 1) + " ms；引导核 " + fmt(r.get("guide_attention_correction_mean_ms"), 1) + " ms",
            ]
        )
    md = "# 第一步上下文确认与已确认上下文引导：方法验证\n\n"
    md += "- 结论必须同时检查覆盖、留出质量和实际请求时间。当前结果只覆盖此处列明的24条正常dense轨迹；历史约1.2×另列，不混入新实测。\n"
    md += "- 产物目录 `" + str(WORK) + "`。飞书只读，论文计划v2 revision34，H3论文计划 revision578。原始75文件、72分支审计和工作区原有修改见audit。\n\n"
    md += "## 一、主表：真实闭环\n\n" + table(["方法", "第一步普通背景达标/全部实际提交", "后续净新增达标占全片", "质量", "完整请求秒数", "额外策略/打包开销"], rows)
    md += "- 观察：全部新增方案和原freeze的平均MUSIQ/Laplacian均低于dense；本轮未建立画质非劣，不能称无损加速。请求均值按4prompt×2seed等权；±为各输入3次重复SD的均值，不是跨不同帧数视频的混合波动。所有额外匹配、修正、验证、引导和保存均计时。策略和打包为诊断计时，不能简单全算新增开销；实际差值以配对请求为准。引导核的CUDA event只测同mask注意力差分及相加，含在DiT中；特征/验证/打包另列。\n\n"
    md += "## 二、设置、冻结参数与防泄漏\n\n"
    md += "- spec-h3 `71b4e9dc`，单卡 RTX5090，1344×768，HHHH，90%稀疏 Sage2，LightVAE，原生tau .2/max .6/格点stride2/bucket1024/current sigma。四步video σ为1、.947368443、.857142866、.666666687、0；x0=x+σv。forward实际编号1–4，原实现索引0–3。原freeze在实际2/3后用当步−前步决定，提交当前草稿。\n"
    for split in SPLITS:
        md += "- " + split + "：" + ", ".join(SPLITS[split]) + "，各seed0/1。同prompt全部seed只属于一个split。\n"
    md += (
        "- 测试参数冻结于 "
        + params["frozen_utc"]
        + "。第一步固定 "
        + params["first_method"]
        + "；后续固定layers48/49、β=.75，保留原稀疏连接，q=1。训练/校准未显示稳定正净收益，仍测非零候选以得到其成本和负面结果。\n"
    )
    md += (
        "- 三容限为 "
        + ", ".join(fmt(x, 8) for x in params["tolerances"]["1"])
        + "，来自cal第3步Direct误差10/25/50分位，所有步共享。误差=96坐标均方差 /（当步草稿token范数中位数平方/96）；同组候选共享尺度。\n"
    )
    md += "- 候选及在线验证只读当前/过去draft、σ、任务给定参考；未来dense终值仅标签/评估，分支V/均值不用于在线。测试不选参数。A3/A4/A5都是96输入×96输出线性头9312参数，48000训练token；共同64维自身投影，A3额外32维为其冗余投影，A4额外32维为上下文。参数数相同，线性有效秩并不相同，具体见capacity_audit.csv；因此不能把细微差异纯归因于上下文，自身/上下文预测器结论限于本实现。\n"
    md += "- 首尾参考前缀属于预先可见条件，正常编码后覆盖为保存的生成前前缀，用于消除参考编码漂移；编码和覆盖都在请求时间内。Dense闭环须与保存的同seed轨迹精确一致。\n"
    md += "- 非零引导由原生Sage2输出＋同mask加权/未加权差分实现；QK沿用原量化，修正PV用BF16/FP32，与原FP8PV不同。β0原生旁路和配对位等检查单列。B4仅近位置匹配，未严格纹理配平。\n\n"
    md += "## 三、第一步上下文确认\n\n"
    cr = []
    for scene in SPLITS["test"]:
        for method in ["A1", "A2_same025", "A2_local025", "A2_adaptive", "A3", "A4", "A5"]:
            rr = [r for r in coverage if r["scene"] == scene and r["k"] == "1" and r["point"] == "1" and r["region"] == "all" and r["method"] == method]
            if not rr:
                continue
            accepted = sum(int(r["verified_accept"]) for r in rr)
            false = sum(int(r["verified_false_accept"]) for r in rr)
            cr.append(
                [
                    scene,
                    method,
                    fmt(100 * mean(rr, "verified_fraction_full")) + "%",
                    fmt(100 * (1 - false / accepted), 2) + "%" if accepted else "无接受",
                    fmt(100 * mean(rr, "net_fraction_full")) + "%",
                ]
            )
    md += table(["测试prompt", "候选", "阈值后、分桶前接受比例", "实际接受精度", "全部候选净新增达标"], cr)
    md += "- 观察：接受比例、候选净改善和真实分桶后的独立行数不可互换。A1是局部匹配距离的Direct接受；更强的原生全参考最近距离＋原生平滑见a1_native_test.csv。后者校准时三容限都无95%精度有效阈值。A2比较同位置、±2token位移和不同融合强度；错位A5保持相同训练权重。\n"
    md += "- 三容限覆盖曲线见test_coverage_curves.csv；参考像素高纹理背景见texture_coverage.csv；排除已知关键帧时刻、静态/位移/遮挡代理及局部区域见test_coverage.csv。固定背景为左右边缘ROI，无语义分割；遮挡代理不是遮挡真值。\n\n"
    md += "## 四、后续引导配对与来源对照\n\n"
    pr = []
    for scene in ["I02_FACE", "F01_CLAP", *SPLITS["calibration"]]:
        for method in ["B1", "B2", "B3", "B4"]:
            rr = [
                r
                for r in pilot
                if r["scene"] == scene and r["source"].startswith("native") and r["point"] == "1" and r["region"] == "all" and r["group"] == "late" and r["beta"] == "0.75" and r["method"] == method
            ]
            if rr:
                pr.append(
                    [
                        scene,
                        method,
                        fmt(100 * mean(rr, "relative_error_gain")) + "%",
                        fmt(100 * mean(rr, "net_fraction_full")) + "%",
                        sum(int(r["new_qualified"]) for r in rr),
                        sum(int(r["guided_unqualified"]) for r in rr),
                    ]
                )
    md += table(["开发prompt", "对照", "草稿误差降低", "净新增占全片", "新增达标", "反而失准"], pr)
    md += "- 观察：所有配对固定第2步状态、S/U、提交值、噪声、保留预算。B1置信度，B2同总增强量统一，B3同总增强量错位，B4未确认位置诊断。原有真实确认集合、第一步实际集合、精度oracle集合和完美值oracle集合分列pilot_metrics.csv。原精度oracle集合在I02/F01为空；oracle_perfect使用未来终值作强诊断，不能当在线结果。\n"
    md += "- 校准后第3步额外验证阈值三个工作点均无95%精度有效接受，不能把小幅草稿变化写成已实现新增安全提交。closed_draft_effect.csv分列引导相对verify-only以及joint相对first的真实gain/harm；row_budget_attribution.csv列新增/退回token×步数，包含省1/2/3步。\n\n"
    md += "## 五、上下文残差与自身预测\n\n"
    er = []
    for scene in SPLITS["test"]:
        for k in ["1", "2", "3"]:
            for region in ["all", "background"]:
                sub = {
                    m: mean([r for r in candidates if r["scene"] == scene and r["k"] == k and r["region"] == region and r["method"] == m], "normalized_mean_channels_squaredL2")
                    for m in ["A0", "A3", "A4", "A5"]
                }
                if all(sub[m] is not None for m in sub):
                    er.append([scene, k, region, *[fmt(sub[m], 6) for m in ["A0", "A3", "A4", "A5"]], fmt(100 * (1 - sub["A3"] / sub["A0"])) + "%", fmt(100 * (1 - sub["A4"] / sub["A3"])) + "%"])
    md += table(["prompt", "步", "区域", "Direct", "自身A3", "上下文A4", "错位A5", "自身相对Direct降低", "上下文相对自身降低"], er)
    md += "- 观察：此表是正常dense轨迹全片候选误差，不等于当前freeze剩余U误差；同一U上的C0/C1/C2/C3见heldout_mechanism_comparison.csv，机制训练探针另见mechanism_comparison.csv。机制probe用训练prompt，不能与留出结果合并声称泛化。未来分支仅审计与补充历史分析，没有作为在线输入。\n\n"
    md += "## 六、相同预算质量与真实速度\n\n"
    md += "- 固定5%全片背景掩码的第一步Direct/同位置参考/局部参考/自身/上下文/错位比较见jobs和quality_all.csv，掩码由当前可见参考距离选取，其余位置保持dense final，是oracle replay。该对照只隔离提交内容，不提供真实速度。完整原声视频及局部全时长视频保留。\n"
    md += "- 真实闭环逐prompt请求均值、重复SD、DiT分步、峰值显存、额外策略/打包、实际active/context行数见per_prompt_results.csv与active_curves.csv。严格/宽松点是一次实测的质量敏感性，不以其单次耗时声称加速。三步HHH有同口径新实测。\n"
    md += "- MUSIQ全局293×512/局部最长边512，16等距帧；像素L1/L2、灰度Laplacian全时长；DINO主体、CLIP背景、RAFT-small运动、FFT高频、美学和LUFS沿用既有CPU评测。seed间Δσ使用当前每prompt两seed，估计很不稳定，不能等价于原48评测×3seed的非劣验证。\n"
    md += "- 嘴/手只在I02/F01机制对照；正式test无说话人，Sync不适用。机制Sync结果在sync_results.csv；不得把这些训练场景的局部变化写成跨prompt同步改善。\n\n"
    # Actual training-scene mouth/hand diagnostics, kept separate from held-out main table.
    diag = []
    for scene in ["I02_FACE", "F01_CLAP"]:
        for method in ["dense", "HHH", "freeze", "first", "guide", "joint"]:
            q = next((r for r in quality if r.get("prompt_id") == scene and r.get("tag") == method), None)
            if q is None:
                continue
            sp = WORK / "jobs" / (scene + "_seed0") / method / "sync.json"
            sy = json.loads(sp.read_text()) if sp.exists() else {}
            diag.append([scene, method, fmt(q.get("musiq_full")), fmt(q.get("musiq_local")), fmt(q.get("laplacian_local"), 7), fmt(sy.get("sync_c")), fmt(sy.get("sync_d"))])
    md += table(["训练机制样例", "方法", "全局MUSIQ", "嘴/手MUSIQ", "局部Laplacian", "Sync-C", "Sync-D"], diag)
    md += "- 观察：这些是固定参数后的完整闭环输出，但样例属于训练组，seed0单例；Sync-C越大、Sync-D越小通常越好，不作为测试泛化。\n\n"
    md += "## 七、图与完整视频\n\n"
    for name in [
        "first_step_verified_coverage/figure.png",
        "coverage_error_curves.png",
        "paired_guidance_net_gain.png",
        "full_request_latency/figure.png",
        "active_fraction.png",
        "speed_quality_pareto.png",
        "T04_TEXT_local_crops.png",
        "I02_FACE_local_crops.png",
        "F01_CLAP_local_crops.png",
    ]:
        if (WORK / "figures" / name).exists():
            md += "![" + name + "](figures/" + name + ")\n\n"
    manifest = WORK / "videos/manifest.json"
    if manifest.exists():
        media = json.loads(manifest.read_text())
        md += table(
            ["场景", "比较类型", "完整局部视频"], [[x["scene"], x["classification"], "[查看完整原声对照](" + str(__import__("pathlib").Path(x["path"]).relative_to(WORK)) + ")"] for x in media]
        )
    md += "- 观察：对照视频均保留完整时长，组合视频使用第一列音轨，各方法单独原声完整视频在closed目录。PNG仅用于同帧视觉核对。\n\n"
    md += "## 八、局限、失败和判定\n\n"

    md += "- 当前最小实现仅检验±2token低频参考匹配、线性候选、两层稀疏注意力增强，不能排除更强模型；不为弱结果继续叠加复杂模块。\n- β0配对基线捕获曾错误继承非零β，断言拦截后修复并重跑全部cal；保留失败日志。没有带着错误数据进入test。\n- B4未严格配平纹理，B3置信度接近时其对照强度较弱。正常S若未达精度、理想S若为空，其含义分别是确认器与精度要求，不能宣称引导已得到强验证。\n"
    md += "- 验证状态：" + json.dumps(verification, ensure_ascii=False) + "\n"
    md += "- 最终推荐待主表和逐prompt对照核验后写在本报告首部；不把历史1.2×、oracle replay、不同质量工作点的速度混作新增贡献。\n"
    stamp = datetime.datetime.now(datetime.timezone(datetime.timedelta(hours=8))).strftime("%m%d-%H%M")
    name = f"第一步上下文确认与后续引导-{stamp}.md"
    (WORK / name).write_text(md)
    write(WORK / "report_path.json", dict(path=str(WORK / name), timezone="Asia/Shanghai", generated=datetime.datetime.now(datetime.timezone.utc).isoformat()))
    print("REPORT", name, flush=True)


if __name__ == "__main__":
    main()
