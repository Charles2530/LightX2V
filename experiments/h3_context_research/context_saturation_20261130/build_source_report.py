import json
from pathlib import Path

WORK = Path(__file__).resolve().parent
rows = json.loads((WORK / "analysis/sources.json").read_text())
by = {(r["id"], r["group"]): r for r in rows if r["layer"] == "mean"}
text = """#### 实验 3：第 2 次前向的信息来源范数分解

- 结论：其他帧是最大的贡献来源，早、晚定型组的总体组成接近；早定型组的参考图占比较高。嘴部音频占比低于背景，当前联合生成场景没有呈现预期的嘴部音频优势。
- 做法：第 2 次前向取第 0、10、20、49 层，每场景固定 4096 个 query，按区域和早／晚定型分层抽样；早、晚按同轨迹 3→4 像素差 <4／≥4 划分。在原编译基线的注意力算子入口记录 Q、K、V；对采样 query 和所有 key 移除稀疏掩码，以 FP32 重算 softmax 及输出投影贡献。FP8 输出投影按通道尺度还原，关闭 TF32。
- 范数口径：对每个 query–key，先合并各注意力头的 `α·V·W_O` 向量，再取 L2 范数，保留跨头抵消；各来源累加 key 的范数后归一。类别互斥：自身、同帧 3×3 环邻居、同帧其余、其他帧、参考图／关键帧、音频、文本。图像编码器产生的视觉条件也计入参考来源。四层等权平均。

![早晚定型 token 的七类来源贡献](assets/source_contributions_native.png)

- 观察：其他帧占比最高，但这一大类也含有最多的 key；信息增益结合实验 2 的上下文干预判断。

| 场景／定型组 | 自身 | 同帧邻居 | 同帧其余 | 其他帧 | 参考图 | 音频 | 文本 |
|---|---:|---:|---:|---:|---:|---:|---:|
"""
names = ["self", "neighbors", "same_frame_other", "other_frames", "reference", "audio", "text"]
for id_, lab in [("T04_TEXT", "文字"), ("I02_FACE", "人脸"), ("F01_CLAP", "拍手")]:
    for group, label in [("early", "早"), ("late", "晚")]:
        r = by[id_, group]
        text += "| " + lab + "／" + label + " | " + " | ".join(f"{r[n] * 100:.2f}%" for n in names) + " |\n"
i, j = by["I02_FACE", "early"], by["I02_FACE", "late"]
f, g = by["F01_CLAP", "early"], by["F01_CLAP", "late"]
text += f"\n- 观察：早定型组参考图占比在人脸场景高 {(i['reference'] - j['reference']) * 100:.2f} 个百分点，在拍手场景高 {(f['reference'] - g['reference']) * 100:.2f} 个百分点；同帧邻居占比则更偏向晚定型组，各来源需要分别解释。\n"
text += """
| 场景／区域 | 自身 | 同帧合计 | 其他帧 | 参考图 | 音频 | 文本 |
|---|---:|---:|---:|---:|---:|---:|
"""
for id_, group, lab in [
    ("T04_TEXT", "text", "文字／招牌"),
    ("T04_TEXT", "background", "文字／背景"),
    ("I02_FACE", "face", "人脸／脸部"),
    ("I02_FACE", "mouth", "人脸／嘴部"),
    ("I02_FACE", "background", "人脸／背景"),
    ("F01_CLAP", "hands", "拍手／手部"),
    ("F01_CLAP", "background", "拍手／背景"),
]:
    r = by[id_, group]
    vals = [r["self"], r["neighbors"] + r["same_frame_other"], r["other_frames"], r["reference"], r["audio"], r["text"]]
    text += "| " + lab + " | " + " | ".join(f"{v * 100:.2f}%" for v in vals) + " |\n"
mouth = by["I02_FACE", "mouth"]["audio"] * 100
bg = by["I02_FACE", "background"]["audio"] * 100
tx = by["T04_TEXT", "text"]["audio"] * 100
hands = by["F01_CLAP", "hands"]["audio"] * 100
text += f"\n- 观察：嘴部音频占比为 {mouth:.2f}%，背景为 {bg:.2f}%，文字场景招牌为 {tx:.2f}%；拍手手部为 {hands:.2f}%。贡献占比小仍可能有局部影响：实验 2 的嘴部音频干预增量为 +0.00851。三类场景的音频均与视频联合生成，干净驱动音频的作用需要另测。\n"
text += """
- 三组证据合看：分支方差与单轨迹相邻步差有明显分歧；参考图和空间邻居的干预增加了不确定度；来源分解显示参考贡献与早定型有一定对应。支持先把“上下文饱和”的实证落在参考图和空间邻居上，音频与时间上下文保留任务差异，后续在已知驱动音频的设置中再检验。
"""
(WORK / "experiment3_native.md").write_text(text)
