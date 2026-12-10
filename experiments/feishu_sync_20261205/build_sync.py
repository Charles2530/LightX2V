import csv
import json
from pathlib import Path

OUT = Path(__file__).resolve().parent
ROOT = Path("/mnt/afs_1/charles/experiments")
SCENES = ["T04_TEXT", "I02_FACE", "F01_CLAP"]
SAME = ROOT / "minimax_h3/same_trajectory_20261126"
UNC = ROOT / "context_saturation_20261130"
RISK = ROOT / "context_confirmation_20261201"
HEAD = ROOT / "contextual_repair_20261201"
DEC = ROOT / "context_repair_decision_20261201"
HIST = ROOT / "context_vs_history_20261202/final"
NEW = ROOT / "context_confirm_guide_20261202"
manifest = []


def media(source, name=None):
    source = Path(source)
    if not source.is_file():
        raise FileNotFoundError(source)
    kind = "videos" if source.suffix == ".mp4" else "figures"
    name = (name or source.name).replace(" ", "_")
    dest = OUT / kind / name
    dest.parent.mkdir(exist_ok=True)
    if not dest.exists():
        dest.symlink_to(source)
    manifest.append({"source": str(source), "relative": str(dest.relative_to(OUT)), "bytes": source.stat().st_size})
    return f"![{dest.stem}]({dest.relative_to(OUT)})"


def fig(source, name, observation):
    return "\n" + media(source, name) + "\n\n- 观察：" + observation + "\n"


def table(headers, rows, observation):
    return (
        "\n| " + " | ".join(headers) + " |\n| " + " | ".join(["---"] * len(headers)) + " |\n" + "".join("| " + " | ".join(map(str, row)) + " |\n" for row in rows) + "\n- 观察：" + observation + "\n"
    )


def save(name, text):
    (OUT / name).write_text(text.strip() + "\n")


save(
    "00_latest_summary.md",
    """
## 最新总览：方法选择实验汇总（2026 年 12 月 5 日更新）

- **当前推荐：停止将 Repair 作为主贡献，保留现有相邻步差 token freeze；上下文影响作为机制分析。** 本次补齐同轨迹、分支风险、修正提交、轻量预测头、自身历史对照，以及 12 个 prompt 的第一步确认与后续引导结果。详细表、图和完整原声视频见文末“补充实验总记录”。
- **机制成立，在线增量尚未成立：** 空间邻居和参考条件会影响分支终态方差；T04 招牌存在当前草稿偏离未来均值的区域。但真实上下文预测器未跨场景稳定优于自身历史，严格校准下新增安全提交为 0。
- **最新留出闭环实测：** 四步 29.527 秒，三步 23.622 秒，现有 freeze 25.695 秒；第一步修正 25.705 秒、后续引导 25.769 秒、联合 25.812 秒。现有 freeze 为四步的 1.149×，新增方法没有进一步提速。平均质量低于四步，尚未建立无损加速。
- **第一步与后续方法：** 排除条件关键帧时刻后，普通目标背景安全提交覆盖率为 0；后续引导净新增达标约占全片 0.0018%，实际新增跳步为 0。星舰参考族有局部质量改善，但两个 prompt 共用参考，适用范围仍局部。
- **阅读口径：** 本总览与文末汇总反映新增结果；其间保留的原“一至九”节是 11 月 26 日的历史记录，其中后续计划已有部分完成。离线 oracle 分析、oracle replay 和真实推理分别记录，历史约 1.2× 与本轮实测分列。
""",
)

foundation = """
## 补充实验总记录：轨迹、上下文与方法选择

### 一、共同设置与证据范围

- 模型：LightX2V spec-h3，H3 四步蒸馏，90% 稀疏 Sage2 注意力、LightVAE，1344×768、24 fps。四步 HHHH 表示四次完整前向，三步 HHH、两步 HH 分别为独立三步、两步时间表。
- 草稿：第 k 次实际前向后的 clean draft 为 d(k)=x+σv，在 Euler 更新前记录。实际前向 1–4 对应保存索引 0–3。视频 σ 为 [1, 0.947, 0.857, 0.667, 0]；音频 σ 为 [1, 0.900, 0.750, 0.500, 0]。
- 原生 freeze：实际第 2、3 次前向后，用当步与前步的草稿差作判断，提交当前草稿；默认 τ=0.2、冻结上限 0.6、空间格点间距 2、行长度分桶 1024、保留上下文按当前 σ 加噪。
- 证据类型：dense oracle analysis 比较保存的完整轨迹与未来分支；oracle replay 固定其余位置的 dense 轨迹、只替换提交值；real inference 运行实际闭环，后续草稿由该方法自身产生。oracle 分支均值是随机续采平方风险的上限参照。
- 质量：全局与局部 MUSIQ、Laplacian、像素误差及已有主体/背景一致性、运动、高频、美学、LUFS；说话人补充 Sync-C / Sync-D。局部区域采用固定矩形，覆盖完整时长。
- 历史速度竞争基线：旧评测四步 29.867 秒、三步 23.828 秒、两步 17.867 秒。两步 MUSIQ −1.50σ、Laplacian −1.32σ，明显变软。feature caching、中间步低分辨率和 JEV 尝试尚无稳定优势；完整旧记录见 H3 论文计划。
"""
foundation += table(
    ["场景 / 任务", "帧数", "目标 token", "目标格点", "条件行", "每分叉点分支"],
    [
        ["文字 T04 / T2AV", 243, 72576, "72×24×42", 0, 8],
        ["人脸 I02 / I2AV", 192, 57456, "57×24×42", 1008, 8],
        ["拍手 F01 / FL2AV", 124, 37296, "37×24×42", 2016, 8],
    ],
    "每个视频 token 为 24 个 latent 通道的 2×2 patch，共 96 个坐标；风险统计排除条件帧、音频和文本。三个场景、三个分叉点各 8 个分支，共复用 72 个分支。",
)
foundation += (
    "\n### 二、同一条四步轨迹中 token 是否逐步定型\n\n- 结论：已经稳定的 token 大部分继续稳定，最后一步仍主要修正文字符号、嘴部、发丝和手部。三列草稿来自同一次四步推理；该机制实验使用 SP2。\n"
)
foundation += fig(SAME / "assets/same_trajectory_5col.png", "same_trajectory.png", "第 2、3、4 次前向草稿及 2→3、3→4 差值对应同一轨迹；两列差值热图共用 0–16+ 灰度差色标。")
foundation += table(
    ["场景", "相邻步", "平均像素差", "差 <4", "低 / 高纹理均差", "latent 平均差"],
    [
        ["文字", "2→3", "6.36", "44.2%", "2.68 / 17.36", ".188"],
        ["文字", "3→4", "3.74", "66.2%", "1.61 / 9.81", ".121"],
        ["人脸", "2→3", "4.11", "63.8%", "1.79 / 9.58", ".113"],
        ["人脸", "3→4", "3.21", "69.6%", "1.62 / 6.91", ".104"],
        ["拍手", "2→3", "4.81", "66.8%", "1.00 / 14.43", ".122"],
        ["拍手", "3→4", "3.72", "69.8%", ".99 / 10.69", ".112"],
    ],
    "像素差按 32×32 像素×4 帧的灰度绝对差统计，范围 0–255；低/高纹理分别为最终草稿 Laplacian 后 50% / 前 10%。latent 指标为相邻草稿 L2 除以当步 token 范数中位数。",
)
foundation += table(
    ["场景", "已稳定后仍稳定", "未稳定后转稳定", "d23–d34 相关"],
    [
        ["文字", "99.3%", "40.1%", ".852"],
        ["人脸", "97.6%", "20.2%", ".806"],
        ["拍手", "97.1%", "14.7%", ".883"],
    ],
    "同轨迹稳定保持率为 97.1–99.3%。旧独立采样比较中文字保持率仅 75.0%、最终稳定比例 38.2%；改为同轨迹后分别为 99.3%、66.2%，更支持逐步定型。",
)
foundation += "\n- 视频：seed 0，1344×768、24 fps，三行分别为 243 / 192 / 124 帧；每格为完整草稿视频并保留原声。\n"
foundation += table(
    ["场景", "第 2 次前向", "第 3 次前向", "第 4 次前向"],
    [[s] + [media(SAME / s / f"step_{k}.mp4", f"trajectory_{s}_step{k}.mp4") for k in [2, 3, 4]] for s in SCENES],
    "文字逐步收细节，人物嘴形和发丝继续微调，拍手变化集中于两手交界；背景更早稳定。",
)
foundation += "\n### 三、分支不确定度与上下文干预\n\n- 结论：未来分支方差与相邻步差有不同的空间模式；同帧邻居和参考图确实影响终态分散度。\n- 做法：从第 1、2、3 次前向状态分叉，每个未来节点按 (1−σ)·当前草稿+σ·新噪声重新加噪，直到最终输出。每点 8 个分支；V 为 token 通道协方差迹，除以 dense 最终 token 范数中位数平方。本节沿用 N−1 方差。\n"
foundation += fig(UNC / "assets/uncertainty_3scenes.png", "uncertainty.png", "V 三列共享色标，像素相邻差使用单独的 0–16+ 色标。文字差值集中于招牌，而方差更分散。")
foundation += table(
    ["场景", "V¹", "V²", "V³", "V² 与像素 d23 相关", "大差低 V / 小差高 V"],
    [
        ["文字", ".12425", ".05079", ".01936", ".338", "5.41% / 1.32%"],
        ["人脸", ".05001", ".02198", ".01335", ".517", "1.27% / 4.47%"],
        ["拍手", ".03726", ".02055", ".01441", ".645", "2.01% / 3.65%"],
    ],
    "文字招牌中大差低 V 占该区域 33.39%；人脸和拍手背景的小差高 V 分别占该区域 7.10% 和 7.45%。该表的“大差”是像素 d23，后文 latent 分组另列。",
)
foundation += table(
    ["干预增量 G", "文字", "人脸", "拍手"],
    [
        ["去音频，全图", "−.00053", "+.00134", "−.00213"],
        ["去参考，全图", "不适用", "+.01536", "+.00945"],
        ["去同帧邻居，背景探针", "+.04805", "+.03702", "+.04350"],
        ["去相邻帧，探针", "−.01007", "−.00226", "+.00047"],
    ],
    "G 为移除来源后的 V 减正常 V，配对使用相同未来噪声。同帧邻居与参考的正增量最稳定；时间干预方向混合。嘴部音频增量 +.00851，手部 −.00314，音频噪声替换存在分布变化，暂留作分析。",
)
for name, obs in [
    ("reference", "移除参考使人脸、拍手背景方差增大。"),
    ("spatial", "同帧邻居被扰动后，多个背景探针方差上升。"),
    ("temporal", "前后 latent 帧干预没有呈现跨任务一致的正增量。"),
    ("audio", "说话嘴部与拍手方向不同，音频尚不适合作为主方法信号。"),
]:
    foundation += fig(UNC / f"assets/gain_{name}.png", f"gain_{name}.png", obs)
foundation += "- 注意力来源范数分析：重算使用稠密 softmax，缺少真实 Sage2 mask，且来源 key 数量不同；这轮结果暂缓用于来源占比的论文论证。\n"
foundation += table(
    ["场景", "第 2 次前向分叉的代表视频"],
    [[s, media(UNC / s / "full_k2_b0.mp4", f"branch_{s}_k2_b0.mp4")] for s in SCENES],
    "保留完整画面与原声。代表分支未见明显整体质量崩溃；早期分叉可改变构图、姿态与口型，V 对应这套随机续采分布。",
)
save("01_trajectory_context.md", foundation)

r = """
### 四、真实提交风险：低方差是否足以直接冻结

- 结论：分支风险 R 比 V 更能识别“终态集中但当前草稿偏离”的 token；这种离线信息尚未转化为稳定的局部画质收益。
- 定义：μ 为分支终态均值；V=mean||Y−μ||²；B=||μ−d||²；R=mean||Y−d||²；真实 dense 损伤 L=||Ydense−d||²。这里 V 使用 N 分母，所有平方指标除以 dense 最终 token 范数中位数平方，保存原值与 log1p。R=V+B 的最大原始误差为 2.84×10⁻¹⁴。
- 判据：评价标签为各场景、各步骤 L 超过全片 75 分位；1000 次 token 成对 bootstrap。可在线相邻差用 d(k)−d(k−1)。旧定义 S(k)=||d(k+1)−d(k)||²读取未来，且 S(3)=L(3)，其满分属于恒等关系。
"""
r += table(
    ["场景 / k=3", "自身相邻差 AUROC", "V AUROC", "R AUROC", "R 的 AP"],
    [
        ["文字", ".703", ".762", ".819", ".649"],
        ["人脸", ".730", ".811", ".852", ".668"],
        ["拍手", ".748", ".786", ".832", ".642"],
    ],
    "R 比因果相邻差高 .084–.122 AUROC。R 的 95% token-bootstrap 区间分别为 [.815,.822]、[.848,.855]、[.828,.837]；这反映视频内 token 波动。",
)
r += table(
    ["第 2 步极端集合", "token 数", "高损伤比例", "V AUROC", "R AUROC"],
    [
        ["文字大 S 低 V", 2629, "64.1%", ".459", ".690"],
        ["人脸大 S 低 V", 434, "34.6%", ".569", ".658"],
        ["拍手大 S 低 V", 354, "37.0%", ".535", ".607"],
    ],
    "文字大差低 V 中仍有较高直接提交损伤，低 V 本身不足以支持直接提交。此表沿用步骤对应的未来 S，仅用于诊断。",
)
r += fig(RISK / "assets/T04_TEXT_k2_quadrants.png", "risk_quadrants.png", "文字第 2 步的低 V token 可同时具有较大冻结损伤，需要把方差与草稿偏差分开。")
r += fig(
    RISK / "assets/replay_local_quality.png",
    "risk_replay_local.png",
    "30% / 50% 固定预算的 R-only 与 S-only 局部 MUSIQ 最大差仅 0.36σ，局部 Laplacian 最大差 0.52σ；文字 50% 全图 MUSIQ 有 +1.08σ，招牌仅 +0.23σ。",
)
r += "\n### 五、Repair Commit：oracle 上限、简单预测器与轻量头\n\n- 结论：oracle 修正上限存在，但简单邻居、参考拷贝和小 residual head 没有稳定复现；对应上下文打乱后，性能也没有稳定恶化。\n- 第 2 步文字招牌的大 S 低 V 集合为 1802 个 token，占招牌 12.64%；oracle μ 使到 dense 终态的平均损伤降低 55.5%，92.23% token 得到改善。\n"
r += table(
    ["场景 / 第 2 步区域", "Direct", "Oracle μ", "空间加权", "自身 MLP", "上下文 MLP", "打乱上下文 MLP"],
    [
        ["文字招牌", ".06596", ".02936", ".2291", ".06477", ".06590", ".06590"],
        ["人脸嘴部", ".04218", ".01661", ".1857", ".04191", ".04230", ".04195"],
        ["拍手手部", ".03969", ".02018", ".1534", ".03987", ".03947", ".03957"],
    ],
    "指标为相同选集到 dense 的归一化平方损伤。嘴部和手部交集仅 10 / 63 个 token；文字集合更大。oracle 收益并未自动变成邻居重建能力。",
)
r += """
- 简单预测器：同帧八邻居均值、距离加权、最近邻与局部线性回归；参考同位置、局部最近邻与融合；前后帧及均值；上下文变化残差。随机邻居、参考错位、时间错位作为对照。
- 轻量头：当前 hidden 固定投影 64 维，视觉自身头 4.61 万参数、上下文头 10.44 万参数；LayerNorm→128 维 MLP→96 维残差。三个整视频轮换训练/验证/测试，六个头均在第 1 epoch 取得最佳验证结果；每次训练循环 0.27–1.01 秒，特征构造另计。
- 同预算 replay：上下文头相对 R-direct 的局部 MUSIQ（30% / 50%）为文字 −0.02 / +0.01σ、人脸 +0.07 / −0.07σ、拍手 −0.07 / −0.30σ。该轮停止于离线与 replay，后续在线验证另见下文。
"""
r += fig(HEAD / "training_curves.png", "head_training.png", "小头未形成持续的留出视频改善；增加上下文与打乱对照之间没有稳定差距。")
r += fig(HEAD / "freeze_ratio_quality.png", "head_replay_quality.png", "oracle 与轻量头的局部质量结果方向混合；分支期望平方风险、dense 保真误差和 MUSIQ 分别判断。")
r += "\n#### 预先固定规则下的主线筛选\n\n- 统一改用固定 latent d23 的前 25% 与 V 的后 25% 交集，分母为全部目标视频 token；这一口径与之前像素 d23 的 33.39% 招牌比例不同。\n"
r += table(
    ["判断", "文字", "人脸", "拍手", "结论"],
    [
        ["大差低 V 最大全片占比", "5.96%", "4.14%", "2.67%", "至少两场景 >5% 未满足"],
        ["LOSO 最佳 oracle 收益恢复", "18.5%", "−0.41%", "−3.91%", "50% 标准未满足"],
        ["大差低 V oracle 风险最大降低", "71.1%", "79.9%", "79.7%", "存在理论修正空间"],
    ],
    "留一场景 ridge 没有在三个测试场景恢复足够 oracle 收益，当前不支持 Contextual Repair 作为通用主方法。",
)
r += "- 需保留的局部正结果：F01 解析修正在实际 28.61% 提交时，可匹配 R-direct 在 17.63% 提交时的四项全局/局部指标，多提交 10.98 个百分点；该现象未跨场景复现。\n"
r += fig(DEC / "figures/oracle_recovery.png", "decision_oracle_recovery.png", "最好的非 oracle 恢复主要来自文字第 2 步的自身 ridge，上下文组合未稳定超过它。")
r += fig(DEC / "figures/budget_quality.png", "decision_budget_quality.png", "20%–50% replay 比较提交内容与预算，实际行长度受 1024 分桶影响。")
for base, pattern, label, obs in [
    (RISK / "assets", "{s}_replay50_local.mp4", "风险判据 50% 重放", "固定预算后，风险判据与均值修正的局部收益没有跨三个区域一致。"),
    (HEAD / "videos", "{s}_repair_comparison.mp4", "轻量头修正对照", "完整时长局部对照包含 Direct、oracle 与真实预测器，可观察笔画、嘴形和手指纹理。"),
    (DEC / "videos", "{s}_k2_repair.mp4", "固定规则第 2 步修正", "oracle 改善与非 oracle 可恢复收益存在差距，部分局部外观改善未转化为全局一致结果。"),
]:
    r += "\n#### " + label + "：完整原声对照\n"
    r += table(["场景", "完整时长视频"], [[s, media(base / pattern.format(s=s), f"{base.parent.name}_{s}_{label}.mp4")] for s in SCENES], obs)
save("02_risk_repair.md", r)

h = """
### 六、自身历史与上下文：固定提交位置的公平对照

- 结论：上下文 C 未稳定优于自身历史 B，B 也未跨场景稳定优于 Direct A。严格校准下没有新增安全提交，真实输出回到现有 freeze。
- 方法：A 提交当前草稿；B 由目标 token 自身历史与 σ 预测残差；C 使用共同自身特征，加同帧邻居与可见参考。B/C 各 144 维输入、96 维输出、13920 参数，训练预算每折 24000 个 token，两个视频训练、整视频留一测试。C 以相同权重做空间错位对照。
- 信息时点：第 2 步只读 d1/d2，第 3 步只读 d1/d2/d3；未来分支仅作标签。分支均值采用 4+4 分半交叉评价。相同参数量的线性模型有效秩仍有差异。
"""
h += table(
    ["场景 / 前向后", "A Direct", "B 自身", "C 上下文", "B/A 误差变化", "C/B 误差变化"],
    [
        ["文字 / 2", ".031294", ".030766", ".030885", "−1.69%", "+.39%"],
        ["文字 / 3", ".011702", ".011704", ".011688", "+.02%", "−.14%"],
        ["人脸 / 2", ".023616", ".024149", ".024594", "+2.26%", "+1.84%"],
        ["人脸 / 3", ".008538", ".008590", ".008628", "+.62%", "+.44%"],
        ["拍手 / 2", ".032721", ".032776", ".033710", "+.17%", "+2.85%"],
        ["拍手 / 3", ".010482", ".010627", ".010770", "+1.39%", "+1.34%"],
    ],
    "到分支均值的归一化平方误差，负变化表示改善；只比较原 freeze 在决策后仍计算的同一集合。C 在六组中只有文字第 3 步微幅改善。",
)
h += table(
    ["区域", "第 2 步 B/A", "第 2 步 C/B", "第 3 步 B/A", "第 3 步 C/B"],
    [
        ["文字招牌", "−4.00%", "+.50%", "+.61%", "−.14%"],
        ["文字背景", "−1.37%", "+.81%", "−1.15%", "−.32%"],
        ["人脸嘴部", "−5.00%", "−1.37%", "−2.47%", "−.06%"],
        ["人脸背景", "+14.50%", "+9.12%", "+1.82%", "约 0"],
        ["拍手手部", "−1.20%", "+2.78%", "+2.44%", "+1.37%"],
        ["拍手背景", "+8.21%", "+1.12%", "−.78%", "+1.28%"],
    ],
    "嘴部有小幅上下文收益，背景与手部方向不稳定；没有形成跨三个任务的稳定增量。",
)
h += fig(HIST / "figures/error_change.png", "history_error_change.png", "全片和局部的误差变化分开，局部正值没有改变总体方法选择。")
h += "- 安全提交：容限由训练/校准确定，验证阈值目标精度 95%；B/C 新增 Direct 与 Repair 均为 0，额外节省 token×步数均为 0，省一步/两步均为 0。\n"
h += table(
    ["场景", "dense 请求秒", "freeze 请求秒", "B 请求秒", "C 请求秒", "freeze 对 dense"],
    [
        ["文字", "37.368 ± .416", "33.511 ± .137", "33.468 ± .047", "33.477 ± .012", "1.115×"],
        ["人脸", "30.096 ± .047", "24.641 ± .024", "24.665 ± .014", "24.668 ± .051", "1.221×"],
        ["拍手", "20.627 ± .028", "17.203 ± .019", "17.215 ± .044", "17.203 ± .019", "1.199×"],
    ],
    "同一 GPU、输入和模型实例，预热后交错重复 3 次，±为请求 SD。请求包含编码、DiT、特征/预测/验证、VAE 和原声 MP4 保存，排除模型载入与预热；B/C 与 freeze 输出相同，毫秒级差在重复波动附近。",
)
h += table(
    ["场景", "共同预算累计提交", "A 局部 MUSIQ", "B 局部 MUSIQ", "C 局部 MUSIQ"],
    [
        ["文字", "63.316%", "55.964", "57.662", "58.156"],
        ["人脸", "66.138%", "26.105", "24.844", "25.948"],
        ["拍手", "64.307%", "39.576", "39.030", "39.590"],
    ],
    "强制相同额外 5% 提交集合的真实推理中，C 局部 MUSIQ 高于 B，但相对 A 未跨区域一致；该工作点每配置只做一次正式画质运行。",
)
h += "- 视频条件：三个原场景，seed 0，1344×768、24 fps，243 / 192 / 124 帧。下面 A/B/C 使用同一强制提交集合，播放完整画面与原声。\n"
h += table(
    ["场景", "A 当前草稿", "B 自身历史", "C 正确上下文"],
    [[s] + [media(HIST / "jobs" / s / m / "video.mp4", f"history_{s}_{m}.mp4") for m in ["A_matched", "B_matched", "C_matched"]] for s in SCENES],
    "文字 C 的局部评分提高，但全局 MUSIQ 低于 B；嘴部与手部没有同时优于 Direct，暂保留现有 freeze。",
)
save("03_history_comparison.md", h)

n = """
### 七、第一步确认与后续引导：12 个 prompt 的留出闭环

- 结论：第一步修正未覆盖普通目标背景，后续引导的新增达标极小且未兑现跳步；新增方案平均请求时间均未快于现有 freeze。
- 数据：12 个 prompt×2 个 seed，共 24 条正常 dense 轨迹。按 prompt 划分训练、校准、测试各 4 个，同一 prompt 的所有 seed 在同一组。
- 训练：T01_P1、I02_FACE、F01_CLAP、I04_BAKERY；校准：T03_FACE、I01_P5、F02_RAMEN、F03_BAKERY；测试：T04_TEXT、I03_ANIMAL、I05_SHIP、F04_SHIP。
- 第一步：比较参考相似接受、同位置参考融合、±2 token 局部对应、可靠性自适应融合、自身线性头、加入参考头及错位参考。最终闭环采用局部对应参考融合 0.25。
- 后续引导：第 2 步状态、确认集合 S、其余位置 U、提交值和噪声固定；第 3 步在末两层 48/49 对保留的确认来源增加权重，β=.75、q=1。原 Sage2 sparse mask 保留，非零偏置由原生输出加同 mask 注意力差分实现；修正 PV 使用 BF16/FP32。
- 对照：置信度增强、相同总增强量的统一权重、错位置信度/来源、近位置未确认来源。比较新增达标与反而失准的净差。
- 三档归一化容限：.004679 / .006975 / .010987，由校准集确定，尺度为决策时可见草稿尺度。测试前固定参数。质量评测全局及局部各取完整时长均匀 16 帧，Laplacian 与像素误差按全时长。
"""
n += table(
    ["方法", "第一步普通背景安全提交", "后续净新增达标", "全局 / 局部 MUSIQ", "请求秒", "对四步加速"],
    [
        ["正常四步", "0", "—", "60.230 / 55.946", "29.527 ± .036", "1.000×"],
        ["三步 HHH", "0", "—", "58.813 / 55.615", "23.622 ± .026", "1.250×"],
        ["现有 freeze", "0", "—", "57.988 / 54.730", "25.695 ± .035", "1.149×"],
        ["freeze＋第一步", "0", "—", "58.908 / 55.158", "25.705 ± .030", "1.149×"],
        ["freeze＋后续引导", "0", "+.0018%", "57.931 / 54.581", "25.769 ± .032", "1.146×"],
        ["两方法联合", "0", "−.003%", "58.619 / 55.052", "25.812 ± .037", "1.144×"],
    ],
    "测试 4 个 prompt×2 seed 等权，预热后每输入每配置交错重复 3 次，合计 168 次正式请求（含额外验证器诊断组）；±为各输入重复 SD 的均值。新增策略全部纳入请求，时间定义同前。",
)
n += table(
    ["方法", "DiT 秒", "策略/打包诊断毫秒", "引导核毫秒", "Laplacian 对 dense", "请求对 freeze 增量"],
    [
        ["正常四步", "23.586", "0", "0", "0", "—"],
        ["三步", "17.685", "0", "0", "−4.87%", "−2.073 秒"],
        ["现有 freeze", "19.739", "6.5", "0", "−7.79%", "0"],
        ["第一步", "19.748", "11.0", "0", "−7.66%", "+10.3 毫秒"],
        ["后续引导", "19.823", "11.0", "52.0", "−7.97%", "+74.9 毫秒"],
        ["联合", "19.843", "15.0", "53.3", "−7.90%", "+117.1 毫秒"],
    ],
    "引导核已包含在 DiT 内；策略/打包是诊断总量。现有 freeze 与新增方法平均质量均低于 dense，两 seed 的 σ 估计较弱。当前没有满足同等质量并额外提速的工作点。",
)
n += fig(NEW / "figures/full_request_latency/figure.png", "latest_latency.png", "新增方法未缩短完整请求，三步 HHH 是本轮更快的现成竞争基线，质量取舍逐 prompt 判断。")
n += fig(NEW / "figures/first_step_verified_coverage/figure.png", "latest_first_coverage.png", "全部第一步实际提交平均占全片 .338%，但排除已知关键帧时刻的普通背景安全覆盖为 0，有纹理背景也为 0。")
n += table(
    ["测试 prompt", "局部参考分桶前接受", "测试接受精度", "全部候选净新增达标"],
    [
        ["T04_TEXT", "0", "无接受", "0"],
        ["I03_ANIMAL", ".148%", "98.82%", "−14.595%"],
        ["I05_SHIP", ".417%", "93.53%", "+.200%"],
        ["F04_SHIP", "1.795%", "83.87%", "+.480%"],
    ],
    "候选覆盖、接受精度和实际分桶行数分别记录。校准时的 95% 接受精度未在两个星舰测试 prompt 保持；少量第一步提交也没有变成整体计算收益，平均多计算 376 个目标 token×步数。",
)
n += fig(NEW / "figures/coverage_error_curves.png", "latest_coverage_curves.png", "正确参考并未形成跨 prompt 稳定的安全覆盖；静态、位移及遮挡代理和高纹理背景详表留在产物。")
n += table(
    ["开发场景", "置信度引导误差降低", "统一增强", "错位增强", "未确认来源"],
    [
        ["人脸 I02", "1.058%", "1.030%", "1.112%", "−.269%"],
        ["拍手 F01", ".491%", ".533%", ".518%", "−.717%"],
        ["校准 I01", ".445%", ".453%", ".473%", "−.206%"],
        ["校准 F02", ".287%", ".316%", ".288%", "−.308%"],
    ],
    "正确置信度增强未稳定优于同总量统一或错位增强。确认来源与未确认来源有差异，但不足以形成新增安全提交。",
)
n += fig(NEW / "figures/paired_guidance_net_gain.png", "latest_guidance_gain.png", "少数位置新增达标，同时也有被引导失准的位置；测试净改善平均仅占全片约 .0018%，实际额外跳过第 4 步为 0。")
n += "- 与残差修正比较：留出 T04 第 2 步自身预测误差降低 1.52%，上下文相对自身再降低 .13%；I03 上下文相对自身增加 .65%，I05/F04 分别增加 .55% / .52%。正确参考与错位参考差距微小。当前结果既未支持通用修正，也未支持通用引导。\n"
n += "\n#### 局部质量与适用范围\n"
n += table(
    ["样例", "第一步对 freeze 全局 MUSIQ", "局部 MUSIQ", "请求变化"],
    [
        ["I05_SHIP", "+2.080", "+.374", "+11.2 毫秒"],
        ["F04_SHIP", "+1.599", "+1.335", "+50.2 毫秒"],
    ],
    "两条星舰 prompt 使用相同参考，当前是特定参考族的质量改善，没有形成独立的跨参考族加速证据。",
)
n += table(
    ["训练机制人脸样例", "Sync-C ↑", "Sync-D ↓", "嘴部 MUSIQ"],
    [
        ["四步", "4.885", "10.688", "26.590"],
        ["三步", "4.337", "10.745", "27.650"],
        ["freeze", "3.251", "11.826", "28.074"],
        ["第一步", "3.694", "11.287", "27.460"],
        ["后续引导", "3.397", "11.849", "27.162"],
        ["联合", "3.261", "11.686", "28.175"],
    ],
    "I02 为训练机制样例 seed 0，嘴部 MUSIQ 与同步方向不完全一致；正式留出集没有说话人或拍手，嘴/手泛化仍待独立测试。",
)
for s in SCENES:
    n += fig(NEW / f"figures/{s}_local_crops.png", f"latest_{s}_crops.png", "同帧裁图用于检查招牌笔画、嘴形或手指边缘；完整画面、全时长原声视频在下一节。")

rows = list(csv.DictReader((NEW / "per_prompt_results.csv").open()))
main = [x for x in rows if x["point"] == "1" and x["method"] in ["dense", "HHH", "freeze", "first", "guide", "joint"]]
if not main:
    raise RuntimeError("Missing main point 1")
n += "\n#### 逐 prompt 的实际请求与质量\n"
for scene in ["T04_TEXT", "I03_ANIMAL", "I05_SHIP", "F04_SHIP"]:
    rr = []
    for m, label in [("dense", "四步"), ("HHH", "三步"), ("freeze", "freeze"), ("first", "第一步"), ("guide", "引导"), ("joint", "联合")]:
        v = [x for x in main if x["scene"] == scene and x["method"] == m]
        if len(v) != 2:
            raise RuntimeError((scene, m, len(v)))

        def mean(key):
            return sum(float(x[key]) for x in v) / len(v)

        rr.append(
            [label, f"{mean('request_mean_s'):.3f}", f"{mean('musiq_full'):.3f}", f"{mean('musiq_local'):.3f}", f"{mean('laplacian_full_relative_pct'):+.2f}%", f"{mean('peak_allocated_gib'):.2f}"]
        )
    n += "\n- 测试场景：" + scene + "，两个 seed 平均。\n"
    n += table(["方法", "请求秒", "全局 MUSIQ", "局部 MUSIQ", "Laplacian 对 dense", "峰值显存 GiB"], rr, "方法优劣随 prompt 改变；使用逐 prompt 配对结果判断，平均值不替代局部结构与时间一致性。")
save("04_heldout_methods.md", n)

v = """
### 八、最新闭环的完整原声视频

- 画面条件：seed 0、1344×768、24 fps，沿用各场景完整生成长度；所有单格都是完整画面、完整时长视频。四步、freeze、第一步、引导、联合对应上一节实测配置。
"""
for group, title, obs in [
    (["T04_TEXT", "I03_ANIMAL", "I05_SHIP", "F04_SHIP"], "正式留出场景", "星舰参考族的第一步修正有局部评分改善，其他场景未呈现一致收益；结合正文中的误差、提交覆盖与耗时判断。"),
    (["I02_FACE", "F01_CLAP"], "嘴部与手部机制样例", "嘴部和手部的变化局部且方向混合；这两条属于训练机制样例。"),
]:
    v += "\n#### " + title + "\n"
    v += table(
        ["场景", "四步", "现有 freeze", "第一步修正", "后续引导", "联合"],
        [[s] + [media(NEW / "jobs" / f"{s}_seed0" / m / "video.mp4", f"latest_{s}_{m}.mp4") for m in ["dense", "freeze", "first", "guide", "joint"]] for s in group],
        obs,
    )
v += "\n#### 三步 HHH：完整原声速度基线\n"
for group in [["T04_TEXT", "I03_ANIMAL", "I05_SHIP", "F04_SHIP"], ["I02_FACE", "F01_CLAP"]]:
    v += table(
        ["场景", "三步 HHH"],
        [[s, media(NEW / "jobs" / f"{s}_seed0" / "HHH/video.mp4", f"latest_{s}_HHH.mp4")] for s in group],
        "三步使用自己的时间表，视频对应独立三步推理；正式留出平均请求 23.622 秒，局部质量取舍见主表。",
    )
v += "\n#### 同步播放的完整时长局部视频\n"
v += table(
    ["文字招牌", "人脸嘴部", "拍手手部"],
    [[media(NEW / "videos" / f"{s}_seed0_closed_{region}.mp4", f"latest_{s}_local_full.mp4") for s, region in zip(SCENES, ["sign", "mouth", "hands"])]],
    "局部视频额外展示细节，时长与完整视频一致；上方完整画面视频保留全局构图与原声。",
)
save("05_full_videos.md", v)

sources = """
### 九、方法选择与下一步

- **论文主线建议：停止 Repair，保留现有 token freeze。** token 计算需求有明显异质性，相邻步差能带来实际速度收益；上下文干预影响方差，但当前修正、第一步确认和后续引导尚未形成通用在线增量。
- 最佳动作：当前默认沿用已有因果相邻步差判断，提交当步草稿；未通过在线阈值的位置继续 Active。新 Repair 的严格校准点没有额外安全覆盖。
- 上下文来源：机制证据以空间邻居和参考最稳定；可部署预测上，自身历史与加入上下文均未跨 prompt 稳定改善。时间对齐预测不稳定，音频有分布混杂，暂不纳入主方法排序。
- 质量定位：星舰参考族可保留为局部质量修正发现；新增方法目前没有跨 prompt 同质量更快的证据。三步 HHH 需始终作为真实速度竞争基线。
- 仍需补充的决定性验证：只有出现独立 prompt 上稳定的上下文对自身增益，再扩大训练；若继续第一步方法，先验证新参考族和普通有纹理背景的安全覆盖；若继续后续引导，先取得超出错位/统一增强的实际新增跳步。

### 十、局限与待验证

- 分支均值对应每个未来节点重新加噪的随机分布，与同 seed 的确定性 Euler 终态不同；本汇总分别报告分支风险、dense 保真误差与视频画质。
- 早期三场景只各一个视频，token bootstrap 反映视频内部波动；最新测试每 prompt 仅两个 seed，Δσ 与非劣判断仍不稳定。
- 当前线性模型虽匹配参数和训练预算，有效秩仍不同；轻量 MLP 使用 hidden 投影。负结果约束这些实现，尚未排除更强预测器。
- 正式留出集缺少独立说话人和拍手 prompt；同步及嘴/手图仅是机制样例。邻近未确认来源对照未严格匹配纹理，注意力来源占比实验暂缓采用。

### 十一、复现与产物

- 本次汇总材料：`/mnt/afs_1/charles/codes/5090/LightX2V-main/experiments/feishu_sync_20261205/`。包含各主题 Markdown、来源映射、上传回执与读回记录。
- 原始基线与相邻轨迹：`/mnt/afs_1/charles/experiments/minimax_h3/token_saturation_20261126/`、`/mnt/afs_1/charles/experiments/minimax_h3/same_trajectory_20261126/`。
- 分支与上下文干预：`/mnt/afs_1/charles/experiments/context_saturation_20261130/`，72 个续采分支、草稿、终态、干预结果和完整视频。
- 风险与提交上限：`/mnt/afs_1/charles/experiments/context_confirmation_20261201/`，含风险 AUROC/AP、1000 次 bootstrap、区域统计、提交误差和 30%/50% replay。
- 简单预测器与六个小头：`/mnt/afs_1/charles/experiments/contextual_repair_20261201/`，含预测误差、检查点、划分、训练曲线、重放和负对照。
- 预定义主线选择：`/mnt/afs_1/charles/experiments/context_repair_decision_20261201/`，含 decision_report、decision_table、20%–50% 重放与等质量预算。
- 自身历史对照：`/mnt/afs_1/charles/experiments/context_vs_history_20261202/final/`，采用最终对齐版本，含逐 token/区域误差、校准、真实计时与固定掩码视频。
- 最新 12 prompt：`/mnt/afs_1/charles/experiments/context_confirm_guide_20261202/`，报告《第一步上下文确认与后续引导-1202-2254.md》；重点表为 main_table、per_prompt_results、closed_draft_effect、row_budget_attribution、texture_coverage、quality_frontier、sync_results。
- 已读代码版本：spec-h3 `71b4e9dc03ac842ab6fa0743abb0410f7506a439`；最新实验所读论文计划 v2 revision 34、H3 论文计划 revision 578。当前汇总所读目标实验文档 revision 59。
- 关联计划：[H3 论文计划](https://oi1te0vzc7x.feishu.cn/wiki/ECGpwWNXLiXMP9kLZj2ctCg6n5d)、[论文计划 v2](https://oi1te0vzc7x.feishu.cn/wiki/EJ1DwkfA2isZ2gkqV9Wczjoenqc)。本页集中记录实测，计划文档保留原内容。
"""
save("06_decision_sources.md", sources)
(OUT / "media_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
print(
    json.dumps(
        {
            "markdowns": len(list(OUT.glob("0*.md"))),
            "videos": sum(x["relative"].startswith("videos/") for x in manifest),
            "figures": sum(x["relative"].startswith("figures/") for x in manifest),
            "media_MB": round(sum(x["bytes"] for x in manifest) / 1e6, 1),
        },
        ensure_ascii=False,
    )
)
