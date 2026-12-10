"""Choose method from actual held-out paired evidence, keeping scoped quality gains explicit."""

import csv
import json
from pathlib import Path

import numpy as np
from common import SPLITS, WORK, csv_rows, write


def read(name):
    return list(csv.DictReader((WORK / name).open()))


def mean(rows, key):
    vals = [float(r[key]) for r in rows if r.get(key) not in ["", None]]
    return float(np.mean(vals)) if vals else None


def main():
    per = read("per_prompt_results.csv")
    main = {r["method"]: r for r in read("main_table.csv") if r["point"] == "1"}
    ef = read("closed_draft_effect.csv")
    attrs = read("row_budget_attribution.csv")
    same = read("same_budget_comparison.csv")
    rng = np.random.default_rng(20261202)
    tests = [r for r in per if r["point"] == "1" and r["scene"] in SPLITS["test"]]
    summary = []
    for method in ["HHH", "first", "guide", "joint", "verify"]:
        diffs = []
        for scene in SPLITS["test"]:
            candidates = [r for r in tests if r["scene"] == scene and r["method"] == method]
            base = [r for r in tests if r["scene"] == scene and r["method"] == "freeze"]
            row = dict(
                scene=scene,
                method=method,
                request_delta_ms=1000 * (mean(candidates, "request_mean_s") - mean(base, "request_mean_s")),
                musiq_delta=mean(candidates, "musiq_full") - mean(base, "musiq_full"),
                local_musiq_delta=mean(candidates, "musiq_local") - mean(base, "musiq_local"),
                laplacian_relative_pct=100 * (mean(candidates, "laplacian_full") / mean(base, "laplacian_full") - 1),
                first_safe_background=mean(candidates, "first_safe_background_nonanchor_fraction_full"),
                first_actual=mean(candidates, "first_committed_fraction"),
                extra_token_steps=mean(candidates, "extra_target_token_steps_vs_freeze"),
            )
            summary.append(row)
            diffs.append(row)
        draw = rng.integers(0, 4, (1000, 4))
        for key in ["request_delta_ms", "musiq_delta", "local_musiq_delta"]:
            x = np.array([r[key] for r in diffs])
            ci = np.quantile(x[draw].mean(1), [0.025, 0.975])
            summary.append(
                dict(
                    scene="four-prompt-bootstrap",
                    method=method,
                    statistic=key,
                    value=float(x.mean()),
                    ci_low=float(ci[0]),
                    ci_high=float(ci[1]),
                    note="1000 prompt-cluster bootstrap; only4prompts, I05/F04 share reference family; exploratory",
                )
            )
    csv_rows(WORK / "paired_method_summary.csv", summary)
    native = main["freeze"]
    first = main["first"]
    guide = main["guide"]
    joint = main["joint"]
    dense = main["dense"]
    hhh = main["HHH"]
    guideef = [r for r in ef if r["baseline"] == "verify" and r["method"] == "guide" and r["region"] == "all" and r["point"] == "1"]
    gnet = mean(guideef, "net_fraction_full") or 0
    answer = [
        dict(
            question="第一步有纹理静态背景是否安全提交",
            result="本轮未成立",
            evidence=f"排除关键帧时刻的固定背景ROI达标提交占全片 {100 * float(first['first_safe_background_nonanchor_fraction_full']):.6f}%；全部实际提交 {100 * float(first['first_committed_fraction']):.4f}%；测试精度迁移失效，且整轨迹平均目标token×步数增算 {abs(float(first['extra_target_token_steps_vs_freeze'])):.0f}",
            recommendation="不作为第一步安全背景确认主方法",
        ),
        dict(
            question="已确认token能否带动其他token提前一步",
            result="微小、混合、未兑现额外跳步",
            evidence=f"guide相对verify-only第3步净新增达标平均占全片 {100 * gnet:.6f}%；实际新增跳过token×步数 {float(guide['extra_target_token_steps_vs_freeze']):.0f}",
            recommendation="保留当前两层bias引导负面结果",
        ),
        dict(
            question="正确参考相对自身与错位是否稳定改善",
            result="未跨prompt稳定",
            evidence="留出自身/上下文线性误差详见heldout_mechanism_comparison.csv；第2/3步上下文在3个参考prompt的全片误差未稳定优于自身",
            recommendation="不升级为上下文residual主方法",
        ),
        dict(
            question="最佳方法",
            result="保留现有freeze；星舰参考融合仅作质量特例",
            evidence="第一步在I05/F04改善freeze质量，但两prompt共享星舰参考、普通背景安全覆盖0、无净速度收益",
            recommendation="不组合成两个主方法",
        ),
        dict(
            question="实际加速",
            result=f"freeze {float(native['speed_vs_dense']):.3f}x dense；first/guide/joint {float(first['speed_vs_dense']):.3f}/{float(guide['speed_vs_dense']):.3f}/{float(joint['speed_vs_dense']):.3f}x",
            evidence=f"相对freeze请求增加 {1000 * (float(first['request_mean_s']) - float(native['request_mean_s'])):.1f}/{1000 * (float(guide['request_mean_s']) - float(native['request_mean_s'])):.1f}/{1000 * (float(joint['request_mean_s']) - float(native['request_mean_s'])):.1f}ms",
            recommendation="新增方法没有实测加速；同质量优越性未成立",
        ),
    ]
    csv_rows(WORK / "decision_table.csv", answer)
    p = Path(json.loads((WORK / "report_path.json").read_text())["path"])
    text = p.read_text()
    title, rest = text.split("\n", 1)
    intro = """

- **推荐保留现有 token freeze，不把本轮两项机制组合为论文主方法。** 第一步参考修正没有在普通目标背景获得安全提交覆盖；后续可信来源引导只有很小且方向混合的草稿改善，未兑现额外跳步。最小线性上下文预测也未跨prompt稳定优于自身历史。
"""
    intro += f"- 新实测完整请求均值：四步 {float(dense['request_mean_s']):.3f}s，三步HHH {float(hhh['request_mean_s']):.3f}s，freeze {float(native['request_mean_s']):.3f}s，第一步 {float(first['request_mean_s']):.3f}s，后续引导 {float(guide['request_mean_s']):.3f}s，联合 {float(joint['request_mean_s']):.3f}s。当前freeze为dense的 {float(native['speed_vs_dense']):.3f}×，新增方案均未超过它的平均速度。\n"
    intro += f"- 第一步全部实际提交占全片 {100 * float(first['first_committed_fraction']):.3f}%，但排除关键帧时刻的背景达标提交为0；整条闭环平均多算 {abs(float(first['extra_target_token_steps_vs_freeze'])):.0f} 个目标token×步数。引导净新增达标平均 {100 * gnet:.4f}%全片，实际新增跳步为0。\n"
    for scene in ["I05_SHIP", "F04_SHIP"]:
        row = next(r for r in summary if r["scene"] == scene and r["method"] == "first")
        intro += f"- 需保留的局部适用结果：{scene}第一步参考融合比freeze全局MUSIQ +{row['musiq_delta']:.3f}，局部 +{row['local_musiq_delta']:.3f}，请求变化 {row['request_delta_ms']:+.1f}ms。"
        if scene == "F04_SHIP":
            intro += "两prompt共享星舰参考，不能当作两个独立参考族的泛化；这更接近特定参考族的质量修正。\n"
        else:
            intro += "\n"
    intro += "- 三步HHH平均更快，但各prompt质量差异明显；本轮只有每prompt两个seed，不能据此完成可靠的总体非劣证明。嘴/手只有训练机制样例，正式留出集不支持其跨prompt结论。\n"
    text = title + intro + rest
    text = text.replace(
        "- 最终推荐待主表和逐prompt对照核验后写在本报告首部；不把历史1.2×、oracle replay、不同质量工作点的速度混作新增贡献。",
        "- 最终推荐：现有freeze保持默认。若继续研究，必要的新实验仅是独立星舰以外参考族的第一步质量修正复核；在未获得普通背景安全覆盖或跨prompt引导净收益前，不继续堆叠复杂模块或训练大型head。",
    )
    text += "\n## 九、逐问题回答与下一步\n\n"
    for row in answer:
        text += "- **" + row["question"] + "**：" + row["result"] + "。" + row["evidence"] + "。" + row["recommendation"] + "。\n"
    text += "- 跨prompt一致的是新增机制没有额外目标token×步数收益；质量改善只集中在共享参考的星舰族。I03引导草稿误差下降，I05/F04反而微增，差异发生在残差/前向响应与覆盖，工程开销又进一步抵消速度。\n"
    text += "- 第一部分目标普通背景的测试覆盖受限制：正式test没有独立的有参考图静态人像/拍手背景；静态例子主要在训练/校准。零覆盖仅限定当前四个测试prompt和固定背景ROI，不能外推所有静态背景。\n"
    text += "- 本轮没有证明同等质量下新增方法更快。quality_frontier.csv仅列预定点的实际质量敏感性，n=2σ不稳、补充点单次时间不能用于显著速度声明。\n"
    p.write_text(text)
    write(
        WORK / "final_recommendation.json",
        dict(
            choice="停止把本轮Repair/Guide作为通用主贡献，保留现有token freeze",
            scoped_quality_case="first-step reference blend on shared-reference ship family",
            new_speed_gain=False,
            ordinary_background_safe_commit=False,
            guide_extra_token_steps=0,
            report=str(p),
        ),
    )
    print("CONCLUSIONS_WRITTEN", p, flush=True)


if __name__ == "__main__":
    main()
