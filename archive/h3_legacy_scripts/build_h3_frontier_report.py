"""Build a self-contained relative-path Markdown/HTML video report and ZIP."""

import hashlib
import html
import json
import shutil
import statistics
import subprocess
import zipfile
from pathlib import Path

import cv2
import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from analyze_h3_claps import analyze
from run_h3_frontier_study import EXP, INPUTS, ROOT

ORDER = ["control90", "control95", "adaptive_95_90_85_75", "adaptive_95_90_90_85", "adaptive_95_90_90_dense", "direct90", "reuse_guarded90", "reuse_forced90", "rule90_95", "rule90_95_t04"]
NOTES = {
    "control90": "固定 90%，当前最佳组合的本轮对照",
    "control95": "固定 95%，其他配置同 control90",
    "adaptive_95_90_85_75": "4 步依次 95/90/85/75%；降低末步稀疏率",
    "adaptive_95_90_90_85": "4 步依次 95/90/90/85%",
    "adaptive_95_90_90_dense": "4 步依次 95/90/90/0%；末步同一低精度内核保留全部块，并非 BF16 attention",
    "direct90": "固定 90%；直接 top-k → 按块序排序 → 增量 LUT，消除中间掩码及串行扫描",
    "reuse_guarded90": "直接 LUT；第 2/3 步每层采样 QK 相对变化 < 0.15 时复用；首末步重算",
    "reuse_forced90": "直接 LUT；第 2/3 步强制复用首步每层路由；首末步重算",
    "rule90_95": "直接 LUT；第 2/3 步 QK 变化 < 0.15 取 95%，否则 90%；未训练的本地规则，非 JEV",
    "rule90_95_t04": "同本地规则，阈值改 0.4；观察本场景 0.15 触发率后补做，非独立验证集",
}


def load(p):
    return json.loads(p.read_text())


def equality(a, b):
    ca, cb = cv2.VideoCapture(str(a)), cv2.VideoCapture(str(b))
    mse = 0.0
    mae = 0.0
    n = 0
    equal = 0
    frames = 0
    while True:
        oka, x = ca.read()
        okb, y = cb.read()
        assert oka == okb
        if not oka:
            break
        assert x.shape == y.shape
        d = x.astype(np.float32) - y.astype(np.float32)
        mse += float(np.square(d).sum(dtype=np.float64))
        mae += float(np.abs(d).sum(dtype=np.float64))
        n += d.size
        equal += int(np.array_equal(x, y))
        frames += 1
    ca.release()
    cb.release()

    def audio(p):
        return np.frombuffer(subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(p), "-map", "0:a:0", "-f", "f32le", "-"]), dtype="<f4")

    x, y = audio(a), audio(b)
    assert x.shape == y.shape
    return {
        "frames": frames,
        "identical_frames": equal,
        "pixel_mae_0_255": mae / n,
        "pixel_mse_0_255": mse / n,
        "decoded_audio_identical": bool(np.array_equal(x, y)),
        "audio_max_abs": float(np.max(np.abs(x - y))),
    }


def main():
    pkg = EXP / "MiniMax_H3_frontier_experiments_20261022"
    pkg.mkdir(exist_ok=True)
    for d in ["videos", "images", "metrics", "configs", "inputs", "scripts", "logs"]:
        (pkg / d).mkdir(exist_ok=True)
    if (EXP / "reuse_artifact_comparison.jpg").exists():
        shutil.copy2(EXP / "reuse_artifact_comparison.jpg", pkg / "images/reuse_artifact_comparison.jpg")
    for p in INPUTS.iterdir():
        if p.is_file():
            shutil.copy2(p, pkg / "inputs" / p.name)
    frozen = load(INPUTS / "frozen.json")
    for filename, digest in frozen["sha256"].items():
        assert hashlib.sha256((INPUTS / filename).read_bytes()).hexdigest() == digest, filename
    effects = load(EXP / "manual_effects.json") if (EXP / "manual_effects.json").exists() else {}
    rows = []
    for name in ORDER:
        run = EXP / "runs" / name
        if not (run / "metrics.json").exists():
            continue
        m = load(run / "metrics.json")
        if m.get("status") != "complete":
            continue
        assert m["seed"] == 42 and m["prompt"].strip() == (INPUTS / "prompt.txt").read_text().strip()
        for key in ["first_frame", "last_frame"]:
            assert m["inputs"][key]["sha256"] == frozen["sha256"][key + ".png"]
        requests = [r for r in m["requests"] if r["measured"]]
        times = [r["wall_s"] for r in requests]
        diag = EXP / "diagnostics" / name
        video = run / "measured_1_seed42.mp4"
        if not (diag / "events.json").exists():
            analyze(video, diag)
        ev = load(diag / "events.json")
        for i, r in enumerate(requests, 1):
            shutil.copy2(Path(r["output"]), pkg / "videos" / f"{name}_{i}.mp4")
        shutil.copy2(run / "config.json", pkg / "configs" / f"{name}.json")
        shutil.copy2(run / "metrics.json", pkg / "metrics" / f"{name}.json")
        shutil.copytree(diag, pkg / "images" / name, dirs_exist_ok=True)
        shutil.copy2(EXP / f"{name}.log", pkg / "logs" / f"{name}.log")
        routing = []
        for p in sorted(run.glob("routing_generation*.json")):
            shutil.copy2(p, pkg / "metrics" / f"{name}_{p.name}")
            rr = load(p)
            if rr and rr[0]["length"] > 100000:
                routing.append(rr)
        audit = None
        if routing:
            rr = routing[-1]
            assert len(rr) == 200 and {(x["step"], x["block"]) for x in rr} == {(s, b) for s in range(4) for b in range(50)}, f"Invalid routing audit: {name}"
            audit = {
                "calls": len(rr),
                "reused": sum(x["reused"] for x in rr),
                "keep_5pct_calls": sum(x["keep_ratio"] < 0.075 for x in rr),
                "median_drift_by_step": {
                    str(s): float(np.median([x["drift"] for x in rr if x["step"] == s and x["drift"] is not None])) for s in range(4) if any(x["step"] == s and x["drift"] is not None for x in rr)
                },
            }
        row = {
            "name": name,
            "count": len(times),
            "wall_mean_s": statistics.mean(times),
            "wall_min_s": min(times),
            "wall_max_s": max(times),
            "dit_s": statistics.mean(r["dit_sum_s"] for r in requests),
            "vae_s": statistics.mean(sum(r["profiles"].get("Run Video VAE Decoder", [])) for r in requests),
            "condition_s": statistics.mean(sum(r["profiles"].get("Run Text Encoder", [])) for r in requests),
            "peak_allocated_gib": max(r["peak_allocated_gib"] for r in requests),
            "visual_candidates": len(ev["visual_event_frames"]),
            "audio_candidates": len(ev["audio_event_times_s"]),
            "pairs": len(ev["matches"]),
            "unmatched_visual": len(ev["unmatched_visual_indices"]),
            "unmatched_audio": len(ev["unmatched_audio_indices"]),
            "median_abs_lag_ms": ev["median_abs_lag_ms"],
            "routing_audit": audit,
            "effect": effects.get(name, "待抽帧复核；未进行完整音画验收"),
            "note": NOTES[name],
        }
        rows.append(row)
    (pkg / "metrics/summary.json").write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
    if (EXP / "router_microbench.json").exists():
        shutil.copy2(EXP / "router_microbench.json", pkg / "metrics/router_microbench.json")
    for n in ["old_baseline_reproduction.json", "baseline_repeat_equality.json", "experiment_scope.json"]:
        if (EXP / n).exists():
            shutil.copy2(EXP / n, pkg / "metrics" / n)
    eq = {}
    if all((EXP / "runs" / n / "measured_1_seed42.mp4").exists() for n in ["control90", "direct90"]):
        target = EXP / "decoded_equality.json"
        if target.exists():
            eq = load(target)
        else:
            eq = equality(EXP / "runs/control90/measured_1_seed42.mp4", EXP / "runs/direct90/measured_1_seed42.mp4")
            target.write_text(json.dumps(eq, indent=2) + "\n")
        shutil.copy2(target, pkg / "metrics/decoded_equality.json")
    fig, ax = plt.subplots(figsize=(11, 5))
    ax.barh([r["name"] for r in rows], [r["wall_mean_s"] for r in rows])
    ax.invert_yaxis()
    ax.set_xlabel("End-to-end request seconds (warmup excluded)")
    for i, r in enumerate(rows):
        ax.text(r["wall_mean_s"] + 0.5, i, f"{r['wall_mean_s']:.2f}s", va="center", fontsize=9)
    ax.set_xlim(0, max(r["wall_mean_s"] for r in rows) * 1.16)
    fig.tight_layout()
    fig.savefig(pkg / "images/speed.png", dpi=140)
    plt.close(fig)
    base = next((r for r in rows if r["name"] == "control90"), None)
    text = [
        "# MiniMax H3：动态稀疏与路由优化实验（2026-10-22）",
        "",
        "本轮是当前 H3 上的无训练实现实验，不是新论文效果的复现。未调用 JEV 或其他外部决策 API，也没有将普通规则控制器称为 JEV。",
        "",
        "## 实验条件",
        "",
        "单张 RTX 5090（物理 GPU 0）；GPU 1 未使用；DiT block CPU offload；FP8 合并的 4 步 SLA 权重；视觉 patch Linear；H3 LightVAE decoder；768×1344、362 帧、24 fps、seed 42。",
        "每个配置先做原生预热和一次完整形状预热，再测正式请求。计时包含条件编码、DiT、VAE、视频保存；模型加载、编译和预热单列在原始 metrics 中，不计入稳态请求。各组串行执行，同一输入；非随机化试验。",
        "正式多次计时仍使用相同 seed，只估计重复运行耗时，不构成多场景质量验证。除注明的三次组外，其余为单次筛选。",
        "",
        "## 输入",
        "",
        "```text",
        (INPUTS / "prompt.txt").read_text().strip(),
        "```",
        "",
        "![首帧](inputs/first_frame.png)\n\n![末帧](inputs/last_frame.png)",
        "",
        "## 完整视频和结果",
        "",
        "视频标签使用相对路径。部分 Markdown 阅读器会禁用内嵌视频，可打开同目录 REPORT.html，或点击每格的完整视频链接。所有视频保留原声。",
        "",
        "![完整请求计时](images/speed.png)",
        "",
        "| 配置 | 次数 | 请求均值 / 范围 s | DiT s | 视频 VAE s | 相对本轮 90% 请求变化 | 效果初筛 | 原声完整视频 |",
        "|---|---:|---:|---:|---:|---:|---|---|",
    ]
    for r in rows:
        n = r["name"]
        delta = f"{(r['wall_mean_s'] / base['wall_mean_s'] - 1) * 100:+.1f}%" if base else "—"
        video = f'<video controls preload="none" width="320" src="videos/{n}_1.mp4" poster="images/{n}/overview.jpg"></video><br>[完整视频](videos/{n}_1.mp4)'
        text.append(f"| {n} | {r['count']} | {r['wall_mean_s']:.3f} / {r['wall_min_s']:.3f}–{r['wall_max_s']:.3f} | {r['dit_s']:.3f} | {r['vae_s']:.3f} | {delta} | {r['effect']} | {video} |")
    text += [
        "",
        "## 配置、探索性音画诊断与路由审计",
        "",
        "以下诊断沿用已有固定 ROI 皮肤区域合并与声能突增候选，未重新调阈值。不是拍手语义标签，也不是同步真值；更小的中位差不能证明更同步。画面判断仅依据抽帧，未完成完整听评。",
        "",
        "| 配置 | 改动说明 | 视觉 / 声峰候选 | 配对数 | 未配视觉 / 声峰 | 配对中位绝对差 ms | 样本概览 / 审计 |",
        "|---|---|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        n = r["name"]
        audit = r["routing_audit"]
        a = f"复用 {audit['reused']}/{audit['calls']}；95% 调用 {audit['keep_5pct_calls']}" if audit else "固定 step schedule / 原实现"
        text.append(
            f"| {n} | {r['note']} | {r['visual_candidates']} / {r['audio_candidates']} | {r['pairs']} | {r['unmatched_visual']} / {r['unmatched_audio']} | {r['median_abs_lag_ms']:.1f} | [概览](images/{n}/overview.jpg)；{a}；[metrics](metrics/{n}.json) |"
        )
    text += [
        "",
        "## 核对与解释",
        "",
        "直接 LUT 优化保留原始 K 去均值、块池化、top-k 选块和递增块遍历次序。微基准覆盖非整块尾部及真实 H3 113270 token、4 heads；逐位比较路由 LUT 和 attention 输出。完整 H3 样本另做解码后逐像素及 PCM 比较，避免把内核等价直接当作视频无损。",
        "",
        "完整样本 direct90 对 control90 的解码比较：",
        "",
        "```json",
        json.dumps(eq, ensure_ascii=False, indent=2),
        "```",
        "",
        "复用策略缓存每层的紧凑增量索引，使用时扩展为后端要求的 LUT；不缓存 K/V 或 hidden state。每次请求清空，首步建立、末步重算。复用判断使用稀疏采样的 Q/K 相对 L2 变化，不等于完整 block-map overlap；阈值 0.15 是未经校准的研究参数。",
        "末步 0% 稀疏仍使用 INT8 QK / FP8 PV 的同一实现及 SLA 蒸馏权重，不是原始 BF16 模型对照。完整序列是联合音视频文本布局，本轮没有实现按模态单独 dense guard。",
        "量化类型已核对本地 sparge_util.py：5090 当前路径为 QK INT8、V/PV FP8；后端名字 sage2 不能替代对实际 kernel 的核查。本轮没有实现或测试 INT4/FP4 新内核。",
        "所有变体质量变化均可能包含采样误差传播。单一拍手场景、同 seed 的结果不足以宣称普适提升。训练型 linear/looped 架构以及更低 bit 的新内核不在本轮已完成项中。",
        "本轮实现为串行研究脚本，包含进程内路由状态，未适配并发推理服务。",
        "",
        "强制复用在约 1.33 秒附近的手影对照（不同配置动作相位会变化，这不是对齐后的画质分数）：",
        "",
        "![路由复用手影对照](images/reuse_artifact_comparison.jpg)",
        "",
        "## 逐样本图片",
        "",
    ]
    for r in rows:
        n = r["name"]
        text += [f"### {n}", "", r["effect"], "", f"![样本概览](images/{n}/overview.jpg)", ""]
    conclusion = EXP / "conclusions.md"
    if conclusion.exists():
        text[4:4] = ["## 本轮结论", "", conclusion.read_text(), ""]
    text += [
        "## 重复生成核对",
        "",
        "旧报告样本与本轮对照的像素差异记录在 [跨轮复核](metrics/old_baseline_reproduction.json)，本轮 control90 两次重复的差异记录在 [重复复核](metrics/baseline_repeat_equality.json)。不能仅靠旧样本与新样本的差异判断优化是否改变模型输出。",
        "",
    ]
    md = "\n".join(text) + "\n"
    (pkg / "REPORT.md").write_text(md)
    # python-markdown is optional; the HTML view is independently generated.
    cards = []
    for r in rows:
        n = r["name"]
        cards.append(
            f'<tr><td>{n}<p>{html.escape(r["note"])}</p></td><td>{r["wall_mean_s"]:.3f}s</td><td>{html.escape(r["effect"])}</td><td><video controls preload="metadata" width="480" src="videos/{n}_1.mp4"></video></td></tr>'
        )
    body = (
        '<h1>MiniMax H3 frontier experiments</h1><p>完整说明见 REPORT.md；全部视频保留原声。画面仅抽帧初筛，未完成完整听评。</p><img width="900" src="images/speed.png"><table><tr><th>配置</th><th>请求均值</th><th>效果初筛</th><th>完整视频</th></tr>'
        + "".join(cards)
        + "</table>"
    )
    (pkg / "REPORT.html").write_text(
        '<!doctype html><html lang="zh"><meta charset="utf-8"><style>body{font-family:sans-serif}td,th{border:1px solid #ccc;padding:10px;vertical-align:top}table{border-collapse:collapse}</style>'
        + body
        + "</html>"
    )
    (pkg / "README.txt").write_text(
        "解压整个文件夹后打开 REPORT.md。若阅读器不播放内嵌视频，请用浏览器打开 REPORT.html。\n视频、图片均为相对路径；请勿单独移动 REPORT 文件。\n视频为正式测量样本，保留原声；3 次计时组的所有正式视频也在 videos/ 中。\n复现实验需要本机 H3 权重、CUDA 环境和 LightX2V；归档不包含模型权重及 Python 依赖。\n报告绘图使用既有 report_20261021/plot_runtime；在原环境可用 PYTHONPATH 指向该目录。\n"
    )
    for n in [
        "run_h3_frontier_study.py",
        "run_h3_frontier_followup.py",
        "run_h3_frontier_rule04.py",
        "h3_frontier_routing.py",
        "bench_h3_frontier_router.py",
        "run_h3_inference_ablation.py",
        "build_h3_frontier_report.py",
        "analyze_h3_claps.py",
        "h3_lightvae_patch.py",
        "h3_vision_linear_patch.py",
        "h3_profile_conditioner.py",
    ]:
        shutil.copy2(ROOT / n, pkg / "scripts" / n)
    for rel in [
        "lightx2v/common/ops/attn/dynamic_sparse_attn.py",
        "lightx2v/models/runners/minimax_h3/minimax_h3_runner.py",
        "lightx2v/common/ops/attn/utils/sla_util.py",
        "lightx2v/common/ops/attn/utils/sparge_util.py",
    ]:
        p = pkg / "scripts" / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(ROOT / rel, p)
    # Every referenced report asset must be present before publishing the ZIP.
    import re

    refs = re.findall(r'(?:src|poster)="([^"]+)"', md) + re.findall(r"\]\(([^)]+)\)", md)
    for ref in refs:
        assert (pkg / ref).is_file(), ref
    assert len(rows) == len(ORDER), f"Incomplete report: {len(rows)}/{len(ORDER)}"
    assert all(r["name"] in effects for r in rows), "Missing manual sample review"
    manifest = []
    for p in sorted(pkg.rglob("*")):
        if p.is_file() and p.name != "manifest.sha256":
            manifest.append(hashlib.sha256(p.read_bytes()).hexdigest() + "  " + str(p.relative_to(pkg)))
    (pkg / "manifest.sha256").write_text("\n".join(manifest) + "\n")
    zip_path = pkg.with_suffix(".zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for p in pkg.rglob("*"):
            if p.is_file():
                z.write(p, p.relative_to(pkg.parent))
    with zipfile.ZipFile(zip_path) as z:
        assert z.testzip() is None
    print(json.dumps({"zip": str(zip_path), "report": str(pkg / "REPORT.md"), "bytes": zip_path.stat().st_size, "rows": len(rows)}), flush=True)


if __name__ == "__main__":
    main()
