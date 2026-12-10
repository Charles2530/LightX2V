"""Portable evidence bundle for the coherent-input repeat study."""

import argparse
import hashlib
import html
import json
import os
import re
import shutil
import statistics as st
import subprocess
import zipfile
from pathlib import Path

from run_h3_inference_sweep import EXP, PYTHON, ROOT


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def read(path):
    return json.loads(path.read_text())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", type=Path, default=EXP / "consistent_20261022")
    parser.add_argument("--prepare-assets-only", action="store_true")
    parser.add_argument("--assemble-only", action="store_true")
    args = parser.parse_args()
    src = args.experiment.resolve()
    assert read(src / "done.json")["status"] == "complete"
    plan = read(src / "plan.json")
    summary = read(src / "summary.json")
    assert len(summary) == len(plan) == 21 and all(r["status"] == "complete" for r in summary)
    out = src / "MiniMax_H3_consistent_inputs_20261022"
    out.mkdir(exist_ok=True)

    def copy(path, relative):
        dest = out / relative
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        return dest.relative_to(out).as_posix()

    def write(relative, value):
        p = out / relative
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(value if isinstance(value, str) else json.dumps(value, ensure_ascii=False, indent=2) + "\n")

    if args.assemble_only:
        finish_report(src, out, read(out / "metrics/summary.json"), read(out / "metrics/event_diagnostics.json"), read(out / "metrics/videos.json"), write)
        return

    frozen = read(src / "inputs/frozen.json")
    for name, digest in frozen["sha256"].items():
        assert sha(src / "inputs" / name) == digest
    for p in (src / "inputs").iterdir():
        if p.is_file():
            copy(p, "inputs/" + p.name)
    for name in ("plan.json", "summary.json", "queue_state.json", "done.json", "diagnostic_protocol.json", "queue.log"):
        copy(src / name, name)
    scripts = (
        "run_h3_consistent_study.py",
        "run_h3_inference_ablation.py",
        "run_h3_inference_sweep.py",
        "h3_vision_linear_patch.py",
        "h3_profile_conditioner.py",
        "h3_lightvae_patch.py",
        "check_h3_lightvae.py",
        "h3_capture_attention.py",
        "h3_attention_candidates.py",
        "bench_h3_attention_candidates.py",
        "analyze_h3_claps.py",
        "build_h3_consistent_report.py",
        "plot_h3_consistent_report.py",
    )
    for name in scripts:
        copy(ROOT / name, "scripts/" + name)
    for rel in (
        "lightx2v/models/video_encoders/hf/minimax_h3/video_vae.py",
        "lightx2v/common/ops/attn/dynamic_sparse_attn.py",
        "lightx2v/common/ops/attn/utils/sla_util.py",
        "lightx2v/models/input_encoders/hf/minimax_h3/qwen3vl_vision.py",
        "lightx2v/models/schedulers/minimax_h3/scheduler.py",
        "LICENSE",
    ):
        copy(ROOT / rel, "source_snapshot/LightX2V/" + rel)
    for p in (src / "research").rglob("*"):
        if p.is_file() and p.suffix in (".json", ".log", ".txt", ".patch"):
            copy(p, "research/" + p.relative_to(src / "research").as_posix())
    previous = EXP / "research_20261021"
    for name in (
        "source_versions.json",
        "reproduction_notes.txt",
        "h3_vae_sage3_enable.patch",
        "Sparse-VideoGen.patch",
        "SageAttention.patch",
        "lightvae_source_version.json",
        "lightvae_weights_metadata.json",
        "lightvae_checkpoint_verified.json",
        "lightvae_mapping_check.json",
    ):
        copy(previous / name, "research/shared_implementation/" + name)
    for rel in ("lightvae/h3_lightvae_decoder.py", "lightvae/base_vae/h3_vae_decoder.py", "lightvae/utils.py", "lightvae/config/h3-lightvae.json"):
        copy(previous / "LightVAE" / rel, "source_snapshot/LightVAE/" + rel)
    for rel in ("svg/kmeans_utils.py", "svg/flashinfer_patch.py", "svg/timer.py", "svg/kernels/triton/permute.py"):
        copy(previous / "Sparse-VideoGen" / rel, "source_snapshot/Sparse-VideoGen/" + rel)
    copy(EXP / "report_20261021/MiniMax_H3_comparison_20261021/metrics/comparison_summary.json", "previous/comparison_summary.json")
    for name in ("vision_patch_linear", "sparse90_vision_patch_linear", "lightvae_decoder", "sparse90_patch_lightvae"):
        copy(EXP / "acceleration_20261021" / name / "metrics.json", "previous/" + name + ".json")
    videos = []
    rows = []
    for item in summary:
        name = item["name"]
        folder = src / "runs" / name
        data = read(folder / "metrics.json")
        measured = [r for r in data["requests"] if r["measured"]]
        assert len(measured) == item["repeats"] and data["status"] == "complete"
        assert data["prompt"] == (src / "inputs/prompt.txt").read_text().strip() and data["seed"] == 42
        if item["task"] == "fl2av":
            for key, filename in [("first_frame", "first_frame.png"), ("last_frame", "last_frame.png")]:
                assert data["inputs"][key]["sha256"] == frozen["sha256"][filename]
        for p in folder.iterdir():
            if p.is_file() and p.suffix in (".json", ".txt"):
                copy(p, f"runs/{name}/" + p.name)
        copy(src / "runs" / f"{name}.log", f"runs/{name}/infer.log")
        for request in data["requests"]:
            path = Path(request["output"])
            videos.append((path, f"videos/{name}/" + path.name, name + " / " + request["phase"]))

        def mean_stage(stage):
            return st.mean(r["profiles"][stage][-1] for r in measured)

        row = {
            **item,
            "n": len(measured),
            "wall_s": st.mean(r["wall_s"] for r in measured),
            "wall_min_s": min(r["wall_s"] for r in measured),
            "wall_max_s": max(r["wall_s"] for r in measured),
            "wall_std_s": st.stdev(r["wall_s"] for r in measured) if len(measured) > 1 else None,
            "dit_s": st.mean(r["dit_sum_s"] for r in measured),
            "text_s": mean_stage("Run Text Encoder"),
            "video_vae_s": mean_stage("Run Video VAE Decoder"),
            "audio_vae_s": mean_stage("Run Audio VAE Decoder"),
            "save_s": mean_stage("Save Audio-Video Output"),
            "peak_allocated_gib": st.mean(r["peak_allocated_gib"] for r in measured),
            "startup_s": data["startup_with_config_warmup_s"],
            "video": f"videos/{name}/" + Path(measured[0]["output"]).name,
        }
        rows.append(row)
    a = read(src / "runs/sla85/config.json")
    b = read(src / "runs/sla90/config.json")
    a["dynamic_sparse_attn_setting"].pop("sparsity_ratio")
    b["dynamic_sparse_attn_setting"].pop("sparsity_ratio")
    assert a == b
    for name in ("config.json", "inputs.json", "metrics.json", "prompt.txt"):
        copy(src / "reference_candidate" / name, "reference_preparation/" + name)
    copy(src / "reference_candidate.log", "reference_preparation/infer.log")
    candidate = src / "reference_candidate/measured_1_seed137.mp4"
    videos.append((candidate, "reference_preparation/source_seed137.mp4", "Reference preparation only; excluded from formal comparisons"))
    manifest = []
    for path, relative, label in videos:
        copy(path, relative)
        probe = json.loads(
            subprocess.check_output(
                ["ffprobe", "-v", "error", "-show_entries", "stream=index,codec_name,codec_type,width,height,r_frame_rate,start_time,duration,nb_frames,sample_rate", "-of", "json", str(path)],
                text=True,
            )
        )
        if not relative.startswith("reference_preparation/"):
            stream = next(s for s in probe["streams"] if s["codec_type"] == "video")
            assert (stream["width"], stream["height"], int(stream["nb_frames"]), stream["r_frame_rate"]) == (1344, 768, 362, "24/1"), path
        decoded = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:v:0", "-map", "0:a:0", "-f", "streamhash", "-hash", "sha256", "-"], capture_output=True, text=True)
        assert decoded.returncode == 0 and not decoded.stderr.strip(), (path, decoded.stderr)
        manifest.append(
            {
                "path": relative,
                "label": label,
                "sha256": sha(path),
                "bytes": path.stat().st_size,
                "streams": probe["streams"],
                "decode_check": "pass",
                "decoded_stream_hashes": decoded.stdout.splitlines(),
            }
        )
    write("metrics/videos.json", manifest)
    write("metrics/summary.json", rows)
    # Diagnostics are CPU-only and run after all GPU timing has finished.
    from analyze_h3_claps import analyze

    events = []
    for row in rows:
        name = row["name"]
        folder = out / "diagnostics" / name
        source = out / row["video"]
        result = analyze(source, folder)
        events.append({"name": name, "task": row["task"], **result})
    write("metrics/event_diagnostics.json", events)
    for p in (src / "reference_diagnostic").glob("*"):
        if p.is_file():
            copy(p, "reference_preparation/diagnostic/" + p.name)
    if (src / "manual_observations.json").exists():
        copy(src / "manual_observations.json", "manual_observations.json")
    plot_env = os.environ.copy()
    plot_env["PYTHONPATH"] = str(EXP / "report_20261021/plot_runtime")
    subprocess.run([PYTHON, str(ROOT / "plot_h3_consistent_report.py"), str(out)], env=plot_env, check=True)
    write("metrics/assets_ready.json", {"status": "complete", "videos": len(manifest), "cases": len(rows)})
    if args.prepare_assets_only:
        return
    finish_report(src, out, rows, events, manifest, write)


def finish_report(src, out, rows, events, manifest, write):
    by = {r["name"]: r for r in rows}
    fp = by["bf16_29step"]
    a = by["sla85"]
    b = by["sla90"]
    patch = by["sparse90_vision_patch_linear"]
    light = by["sparse90_patch_lightvae"]
    single = by["lightvae_decoder"]
    prompt = (src / "inputs/prompt.txt").read_text().strip()

    def drop(old, new):
        return 100 * (1 - new / old)

    lines = [
        "# MiniMax-H3：一致输入复测报告（拍手场景）",
        "",
        "实验标识：20261022。所有正式样本使用同一 prompt、seed=42、1344×768、362 帧、24 fps；单 GPU 0 RTX 5090，CPU offload。没有训练或重新蒸馏。",
        "",
        "## 1. 本轮主要结果",
        "",
        f"- 原始 BF16 29 步、无 LoRA、无稀疏已完成。未预热请求 {fp['wall_s']:.3f} 秒，DiT {fp['dit_s']:.3f} 秒；含启动与加载的进程墙钟 {fp['process_wall_s']:.3f} 秒。",
        f"- 85% → 90% 稀疏率，三次正式请求均值 **{a['wall_s']:.3f} → {b['wall_s']:.3f} 秒**，耗时减少 **{drop(a['wall_s'], b['wall_s']):.2f}%**；DiT **{a['dit_s']:.3f} → {b['dit_s']:.3f} 秒**，减少 **{drop(a['dit_s'], b['dit_s']):.2f}%**。",
        f"- 90% + 视觉 patch 投影优化、保留原 VAE：三次平均 **{patch['wall_s']:.3f} 秒**。进一步加 H3 LightVAE：**{light['wall_s']:.3f} 秒**（范围 {light['wall_min_s']:.3f}–{light['wall_max_s']:.3f}），相对本轮 85% 耗时减少 **{drop(a['wall_s'], light['wall_s']):.2f}%**。",
        f"- LightVAE 单独替换时视频解码 **{a['video_vae_s']:.3f} → {single['video_vae_s']:.3f} 秒**。组合中视频解码 **{patch['video_vae_s']:.3f} → {light['video_vae_s']:.3f} 秒**；具体混合精度与配置区别见后文。",
        "- 输入的主体、服装、背景、镜头范围和动作要求已经统一。输入一致不代表生成模型一定正确执行拍手、返回姿态或声音同步；需结合原声视频与候选事件帧判断。",
        "- 画面检查发现 VAE Sage3 组有明显块状/网格状伪影，且没有完整请求提速，本轮不推荐。LightVAE 组合速度最快，但手部接触处仍有纹理与模糊差异；若优先保留原解码权重，可先比较 90% + 视觉投影优化的完整样本。",
        f"- 21 组完整视频实验已完成。包内 {len(manifest)} 个视频，包括正式重复、被排除的完整形状预热及 1 个参考素材制作片段；它们不是 {len(manifest)} 个独立质量样本。",
        "",
        "[完整视频并列表](VIDEO_COMPARISON.md) · [离线视频对照](compare.html) · [全部原始指标](metrics/summary.json) · [视频与解码校验清单](metrics/videos.json)",
        "",
        "![本轮稳态完整 FL2AV 耗时](images/speed_comparison.svg)",
        "",
        "## 2. 新输入如何消除冲突",
        "",
        "```text",
        prompt,
        "```",
        "",
        "![首尾共同参考图](inputs/first_frame.png)",
        "",
        "首帧与尾帧使用同一张 1344×768 PNG：深蓝 T 恤、灰墙、颈部到腰部、双手分开。Prompt 要求在这个固定近景里拍手，并回到双手分开的姿态，不再混合狐狸文字与蓝鸟图像。最终 prompt 明确让头部位于画面外，与参考画面一致。",
        "",
        "参考图来自本机既有 H3 4 步 FP8/SLA 模型生成的 T2AV 候选片段，seed=137，158 帧；选择零起始第 30 帧（1.25 秒）。候选原 prompt 曾要求脸可见，但实际裁掉脸，因此正式 prompt 已修正镜头描述。没有把这个素材准备片段当正式对照，也没有挑选正式测试结果来反向调整输入。",
        "",
        "参考图是生成素材，可能带有手部或运动模糊瑕疵，不是外部真实视频 ground truth；它只能消除原先明确的语义冲突，不能证明无生成偏差。相同首尾图是返回相同姿态的条件，也可能约束动作自由度；所有 FL2AV 对照一致承担此约束。",
        "",
        "[冻结记录与 SHA256](inputs/frozen.json) · [Prompt 文件](inputs/prompt.txt) · [尾帧](inputs/last_frame.png) · [参考素材制作视频](reference_preparation/source_seed137.mp4)",
        "",
        "每组启动前核对输入校验值；每组 inputs.json 另存实际路径与 SHA256。T2AV 诊断组明确移除参考图，不能当作严格同输入速度比较。旧狐狸实验及 ZIP 保留在原位置，本包以新输入结果为主。",
        "",
        "## 3. 测量方法与完整结果",
        "",
        "85%/90% 及两个 90% 优化组合各正式重复 3 次。其余探索组各 1 次。加速组先执行原生短形状预热，再执行一次实际 1344×768×362 请求并排除，然后测量正式请求。原始 BF16 29 步不预热，只生成一次；不能拿其进程冷启动总耗时与加速组稳态 wall_s 直接做严格加速比。",
        "",
        "wall_s 是 generate 前后 CUDA synchronize 的墙钟，含条件编码、DiT、视频/音频 VAE 和写文件，不含启动、模型加载或预热。DiT 是 Run Dit every step 之和，外层 Run DiT 包含解码和保存，不能作为纯 DiT。峰值显存是该请求的 PyTorch allocated，不等于整个进程的 nvidia-smi 峰值。",
        "",
        "本轮顺序执行、同一个 seed，无交错随机化或多内容统计；三次重复用于测速度，不能当三个独立质量样本。输入变化后，本轮计时不沿用上一轮数字。正式事件统计和最终性能图表放在全部 GPU 测量结束后；组间可查看少量抽帧。",
        "",
        "| 变体 | 次数 | 请求均值 / 范围（秒） | DiT | 条件编码 | 视频 VAE | 峰值 GiB | 原声样本 |",
        "|---|---:|---|---:|---:|---:|---:|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['name']} | {r['n']} | {r['wall_s']:.3f} / {r['wall_min_s']:.3f}–{r['wall_max_s']:.3f} | {r['dit_s']:.3f} | {r['text_s']:.3f} | {r['video_vae_s']:.3f} | {r['peak_allocated_gib']:.3f} | [视频]({r['video']}) / [指标](runs/{r['name']}/metrics.json) |"
        )
    lines += ["", "### 配置区别", "", "| 变体 | 相对 85% 基准的区别 / 注意事项 |", "|---|---|"]
    lines += [f"| {r['name']} | {r['note']} |" for r in rows]
    lines += [
        "",
        "原始 BF16 使用原权重、29 步、dense SDPA、无 LoRA、原始 VAE 和非量化文本骨干；原配置 video/audio shift=12/3、reference_blend。极端配置使用预合并 SLA LoRA 的 FP8 DiT、4 步、Sage2 稀疏、FP8 文本骨干与 VAE、shift=6/3、training_euler。因此 FP 与极端组是整套方案对照，不能把差异单独归因于 FP8。Qwen 视觉塔本身仍是 BF16。",
        "",
        "3/8 步继续使用 4 步蒸馏权重；步数多不代表恢复原模型，步数少也不保证质量。修改 shift 只重新评估已有权重并生成匹配的 AdaLN 推理缓存，没有训练；audio shift 改变去噪时间网格，不等于平移成品音轨。原始 VAE 组同时启用 CPU offload；BF16 DiT 加载时合并同一 LoRA，与预合并 FP8 的舍入路径仍有区别。",
        "",
    ]
    lines += comparison_sections(out, by)
    video_tables = video_comparison_sections(by)
    lines += video_tables
    lines += diagnostic_sections(src, out, events)
    lines += research_sections(out)
    lines += [
        "",
        "## 8. 包内容与复现",
        "",
        "所有 MP4 保留原声。模型、编译器、依赖二进制、约 332 MiB 的 QKV 张量未打包；研究 QKV 可按 capture 脚本重采。脚本保留本机绝对路径，跨机器需映射环境、模型和数据路径。",
        "",
        "```bash",
        "# 原工作目录，已有相同模型及依赖时：",
        "python run_h3_consistent_study.py --output-dir /path/to/experiment",
        "python build_h3_consistent_report.py --experiment /path/to/experiment --prepare-assets-only",
        "# 检查样本与事件帧，保存 manual_observations.json 后：",
        "python build_h3_consistent_report.py --experiment /path/to/experiment --assemble-only",
        "```",
        "",
        "新实验目录必须先准备 inputs/prompt.txt、first_frame.png、last_frame.png、frozen.json；参照所附冻结清单。队列对已完成且可核对的结果跳过，对失败/半成品保留证据并停止，不能把旧目录误当全新实验输出。研究依赖沿用上一轮隔离目录，详见 research/shared_implementation/reproduction_notes.txt。绘图依赖为单独安装的 Matplotlib；不参与生成计时。",
        "",
        "输入图、模型配置、脚本、关键源代码快照、原始日志、计时、事件候选 CSV 与图片均随包提供。manual_observations.json 为静态画面/候选事件检查说明；不是人工听音盲评。manifest.sha256 覆盖包内文件，ZIP CRC 和复制后的 SHA256 单独验证。",
        "",
        "### 全部视频索引",
        "",
        "| 文件 | 内容 | MiB |",
        "|---|---|---:|",
    ]
    lines += [f"| [{Path(v['path']).name}]({v['path']}) | {v['label']} | {v['bytes'] / 2**20:.2f} |" for v in manifest]
    write("REPORT.md", "\n".join(lines) + "\n")
    write("VIDEO_COMPARISON.md", "# 完整原声视频并列对照\n\n[完整报告](REPORT.md) · [离线并排播放器](compare.html)\n\n" + "\n".join(video_tables) + "\n")
    write("compare.html", make_viewer(rows))
    write("README.txt", "先打开 VIDEO_COMPARISON.md 查看完整视频并列表，或用 compare.html 并排播放。详细分析见 REPORT.md。所有 MP4 保留原声；拍手事件图为探索性诊断，不是语义同步 ground truth。\n")
    if (src / "manual_observations.json").exists():
        shutil.copy2(src / "manual_observations.json", out / "manual_observations.json")
    shutil.copy2(Path(__file__), out / "scripts" / Path(__file__).name)
    for target in re.findall(r"\]\(([^)]+)\)", (out / "REPORT.md").read_text()):
        assert (out / target).exists(), target
    package(src, out)


def video_comparison_sections(by):
    groups = [
        ("原始模型与主要加速对照", ["bf16_29step", "sla85", "sla90"]),
        ("稀疏率两端", ["sparse80", "sla90", "sparse95"]),
        ("采样步数", ["steps3", "sla85", "steps8"]),
        ("视频与音频时间网格", ["video_shift12", "audio_shift1p5", "audio_shift6"]),
        ("精度与 offload", ["text_bf16", "dit_bf16_sla4", "text_model_offload"]),
        ("编译、参考图与视觉投影", ["dit_eager", "t2av_no_reference", "vision_patch_linear"]),
        ("视频解码器", ["vae_original_offload", "vae_sage3_enabled", "lightvae_decoder"]),
        ("最终优化组合", ["sla90", "sparse90_vision_patch_linear", "sparse90_patch_lightvae"]),
    ]
    lines = [
        "### 完整视频并列对照",
        "",
        "按用户最新偏好，以完整原声视频为主要效果样本，不另外制作固定时刻截图表。下表每列一个配置，点击即可打开完整视频；需要同时播放时打开 [离线并排播放器](compare.html)，可在三栏中任意选择配置并切换声音。部分 Markdown 阅读器不能内嵌本地视频，因此这里使用可移植的相对路径链接。",
        "",
        "每列视频为第一次正式生成；耗时是该组正式请求均值。三次重复仅用于速度测量。原始 BF16 未预热，T2AV 改变输入条件，比较限制见正文。",
    ]
    for title, names in groups:
        rows = [by[n] for n in names]
        lines += [
            "",
            f"**{title}**",
            "",
            "| 项目 | " + " | ".join(names) + " |",
            "|---|" + "---|" * len(names),
            "| 完整原声视频 | " + " | ".join(f"[播放完整视频]({r['video']})" for r in rows) + " |",
            "| 请求耗时 / 秒 | " + " | ".join(f"{r['wall_s']:.3f}（n={r['n']}）" for r in rows) + " |",
            "| DiT / 秒 | " + " | ".join(f"{r['dit_s']:.3f}" for r in rows) + " |",
            "| 配置区别 | " + " | ".join(r["note"] for r in rows) + " |",
            "| 配置与指标 | " + " | ".join(f"[配置](runs/{r['name']}/config.json) · [指标](runs/{r['name']}/metrics.json)" for r in rows) + " |",
        ]
    return lines + [""]


def comparison_sections(out, by):
    a, b = by["sla85"], by["sla90"]
    patch = by["sparse90_vision_patch_linear"]
    light = by["sparse90_patch_lightvae"]
    old = read(out / "previous/comparison_summary.json")["groups"]
    old_rows = {"sla85": old[0]["wall_s"]["mean"], "sla90": old[1]["wall_s"]["mean"]}
    for name in ("vision_patch_linear", "sparse90_vision_patch_linear", "lightvae_decoder", "sparse90_patch_lightvae"):
        data = read(out / "previous" / f"{name}.json")
        old_rows[name] = st.mean(r["wall_s"] for r in data["requests"] if r["measured"])
    lines = [
        "## 4. 如何解释速度变化",
        "",
        f"本轮 85%→90% 的 DiT 平均节省 {a['dit_s'] - b['dit_s']:.3f} 秒，整段平均节省 {a['wall_s'] - b['wall_s']:.3f} 秒。仅把 DiT 节省放到 85% 总耗时上、固定其余阶段不变，等效减少 {100 * (a['dit_s'] - b['dit_s']) / a['wall_s']:.2f}%；这是算术估算，不是额外测量。条件编码 {a['text_s']:.3f}→{b['text_s']:.3f} 秒、保存 {a['save_s']:.3f}→{b['save_s']:.3f} 秒的变化不能归到稀疏 kernel 的收益中。",
        "",
        "85% 与 90% 名义保留 15% 与 10% 的注意力块；稀疏主体理想工作量减少约 1/3，不意味着整段快 50%。块选择、投影、FFN、CPU offload、输入编码和 VAE 不按相同比例缩短；取整、最小保留块数与 kernel 实现也影响结果。",
        "",
        "视觉 patch 优化把 Qwen 视觉塔中 kernel=stride、无 padding/dilation/groups 扩展的整块 Conv3d 投影改成相同权重的 Linear。数学映射相同，浮点累加不同；每组首次原生预热以实际前 64 个 patch 对照，要求相对 L2 < 0.02 且有限值。保留 BF16 视觉权重，不声称逐位一致或全视频无损。",
        "",
        "[85% 投影验证](runs/vision_patch_linear/vision_patch_validation.json) · [90% 投影验证](runs/sparse90_vision_patch_linear/vision_patch_validation.json) · [LightVAE 组合投影验证](runs/sparse90_patch_lightvae/vision_patch_validation.json)",
        "",
        f"LightVAE 将 36 层原 FP8 解码器换成官方 12 层预训练解码器；本机 Linear/post_quant_conv 使用 FP16、敏感层 FP32、Sage2，原 FP8 编码器、音频模型、时空分块和 latent 统计保持原路径。90%+投影优化基础上，解码 {patch['video_vae_s']:.3f}→{light['video_vae_s']:.3f} 秒，整段 {patch['wall_s']:.3f}→{light['wall_s']:.3f} 秒。这同时改变结构、权重与计算精度，不是单纯删除层数。",
        "",
        "配置内 video_vae_quantized=true 用于先加载原 FP8 编码器所在 checkpoint；实验 hook 随后替换 decoder/post_quant_conv，所以实际解码器以 lightvae_integration.json 为准。未将官方 Lite encoder 或 ComfyUI 专用 INT8 decoder 混入本次试验。",
        "",
        "[LightVAE 实际接入记录](runs/lightvae_decoder/lightvae_integration.json) · [组合接入记录](runs/sparse90_patch_lightvae/lightvae_integration.json)",
        "",
        "### 与上一轮狐狸/蓝鸟输入的计时对照",
        "",
        "| 配置 | 旧输入墙钟（秒） | 新拍手输入墙钟（秒） |",
        "|---|---:|---:|",
    ]
    lines += [f"| {name} | {wall:.3f} | {by[name]['wall_s']:.3f} |" for name, wall in old_rows.items()]
    lines += [
        "",
        "旧表仅用于确认收益是否在本轮输入下重现；两轮 prompt、图像、条件 token 数、编译缓存和运行时间不同，不能把两轮耗时之差视为某个算法的单因素收益。旧输入性能证据位于 previous/，旧视频仍在之前 ZIP 中。当前输入也只有一个人物、场景和 seed，不能推导一般质量排名。",
        "",
    ]
    lines += ["### 其他参数的分阶段分析", ""]

    def delta(name):
        r = by[name]
        return f"{name}：请求 {r['wall_s']:.3f} 秒（相对 85% 为 {r['wall_s'] / a['wall_s']:.3f}×），DiT {r['dit_s']:.3f} 秒"

    lines += [
        f"- 稀疏率两端：{delta('sparse80')}；{delta('sparse95')}。80/95% 各仅一次正式测量，不能用小幅差异给出稳定排序；注意力计算量减少也不保证动作或声音保持一致。",
        f"- 步数：{delta('steps3')}；{delta('steps8')}。3/8 步 DiT 分别为 4 步基准的 {by['steps3']['dit_s'] / a['dit_s']:.3f}× / {by['steps8']['dit_s'] / a['dit_s']:.3f}×；条件编码、解码等固定成本使总耗时不按步数同比缩放。两者仍用 4 步蒸馏权重，质量需看样本。",
        f"- 推理时间网格：{delta('video_shift12')}；{delta('audio_shift1p5')}；{delta('audio_shift6')}。这些设置主要改变模型沿去噪轨迹的取样位置；一次请求的速度起伏不能直接解释音画对齐变化。",
        f"- 关闭 DiT 编译：{delta('dit_eager')}。与基准的纯 DiT 差为 {by['dit_eager']['dit_s'] - a['dit_s']:+.3f} 秒；QKV 捕获只发生在被排除的预热，正式请求不保存 QKV。",
        f"- BF16 文本骨干：{delta('text_bf16')}，条件编码 {by['text_bf16']['text_s']:.3f} 秒，85% 基准为 {a['text_s']:.3f} 秒。这里没有改成原始 29 步 DiT。BF16 DiT + 同一 SLA LoRA 则为 {delta('dit_bf16_sla4')}，仍是 4 步稀疏方案。",
        f"- 整模型文本 offload 组合：{delta('text_model_offload')}，条件编码 {by['text_model_offload']['text_s']:.3f} 秒、视频解码 {by['text_model_offload']['video_vae_s']:.3f} 秒。该组同时改变文本搬运粒度、VAE offload 和 DiT pre/post 驻留策略，只能解释为组合效果。",
        f"- 原始 VAE + offload：{delta('vae_original_offload')}，视频解码 {by['vae_original_offload']['video_vae_s']:.3f} 秒；VAE Sage3 组：{delta('vae_sage3_enabled')}，视频解码 {by['vae_sage3_enabled']['video_vae_s']:.3f} 秒。后者的 DiT 仍是 Sage2 SLA，不能称为全模型 Sage3。",
        f"- 移除参考图的 T2AV：请求 {by['t2av_no_reference']['wall_s']:.3f} 秒，条件编码 {by['t2av_no_reference']['text_s']:.3f} 秒。它改变了任务条件，只用于诊断图像条件带来的开销和动作差异，不纳入严格 FL2AV 加速排名。",
        "",
    ]
    return lines


def diagnostic_sections(src, out, events):
    observations = read(src / "manual_observations.json") if (src / "manual_observations.json").exists() else {"cases": []}
    lines = [
        "## 5. 拍手与声音：证据和局限",
        "",
        "本轮不仅检查音视频流的起点和长度，还保存了固定手部区域的视觉轨迹、音频 RMS 波形、候选事件时间和邻近帧。诊断阈值在任何正式输出产生前，使用参考素材制作片段固定；不根据正式结果拟合时间偏移，也不平移或修改任何音轨。",
        "",
        "视觉候选是固定 ROI 内两个肤色连通区域合为一个的时刻，不是手掌接触的 ground truth。遮挡、运动模糊、手部畸形、衣物颜色或取景变化都可能产生假事件；0 个候选也可能是检测失败。音频候选是 10 ms RMS 窗、5 ms hop 的正向能量变化峰，不是经过分类器确认的拍手声。",
        "",
        "候选按时间顺序做一对一匹配，窗口 ±300 ms，先最大化匹配数再最小化绝对时间差；同时列出未匹配事件。周期性拍手可能误配相邻周期，从而得到误导性的低误差；不能只看中位数宣布同步修复。24 fps 的一帧约 41.7 ms，模糊接触帧还存在额外定位歧义。此处没有人工盲听、人工完整事件标注或可信语义同步评分。",
        "",
        "[固定诊断方案](diagnostic_protocol.json) · [全部候选指标](metrics/event_diagnostics.json) · [参考片段检查](reference_preparation/diagnostic/events.json)",
        "",
        "| 变体 | 视觉 / 声峰候选 | 匹配数 | 未配视觉 / 音频 | 配对中位绝对差 ms（探索性） | 轨迹与候选帧 |",
        "|---|---:|---:|---|---:|---|",
    ]
    for r in events:
        name = r["name"]
        value = "—" if r["median_abs_lag_ms"] is None else f"{r['median_abs_lag_ms']:.1f}"
        note = "；T2AV 取景未受相同图像约束，ROI 诊断更不可靠" if r["task"] == "t2av" else ""
        candidates = sorted((out / "diagnostics" / name).glob("visual_events_*.jpg"))
        contacts = " ".join(f"[事件页{i + 1}](diagnostics/{name}/{p.name})" for i, p in enumerate(candidates)) or "无合并候选帧"
        lines.append(
            f"| {name}{note} | {len(r['visual_event_times_s'])} / {len(r['audio_event_times_s'])} | {len(r['matches'])} | {len(r['unmatched_visual_indices'])} / {len(r['unmatched_audio_indices'])} | {value} | [轨迹](diagnostics/{name}/timeline.png) · [概览](diagnostics/{name}/overview.jpg) · {contacts} |"
        )
    lines += [
        "",
        "每个目录另附 visual_trace.csv、audio_envelope.csv、events.json。事件图片每行红框是自动候选，左右分别是前后两帧。请先核对红框是否真接触，再播放对应原声；音频峰的时间靠近只支持候选对齐，不能证明声音类别、自然度或语义因果正确。",
        "",
        "本轮具体观察：原始 BF16 为 30 个视觉候选 / 30 个声峰候选，配对中位绝对差约 50 ms；最终 LightVAE 组合为 32 / 32、31 对匹配、约 55 ms。该差异小于一帧时长，且候选定位有偏差，不能据此宣布最终组合同步更好或更差。检查前六个候选的连续帧可见接近、重叠和再次分离，但若干红框处仍有明显运动模糊，接触定位约有一帧歧义。",
        "",
        "原始 BF16 与主要加速组早期可见重复接触大约每半秒发生一次，不能简单认为输出严格实现了 prompt 的“缓慢拍几次”。最终组合音频能量图在约 14.2 秒后出现持续抬升，原始 BF16 图则保持较分离的脉冲；这是能量轨迹差异，未对声音类别作判断，请重点播放末尾。VAE Sage3 图中手部网格伪影导致额外区域合并候选（42 个视觉候选、31 个声峰），不应把 42 当作真实拍手次数。",
        "",
        "### 助手对抽帧和候选页的视觉检查",
        "",
        "以下由助手查看抽帧和候选事件页后记录，仅描述可见帧，不是人类评审或完整视频听音评分。没有用文件哈希变化当作可见质量差异。",
        "",
        "| 变体 | 画面观察 | 事件帧核对 / 限制 |",
        "|---|---|---|",
    ]
    for r in observations.get("cases", []):
        lines.append(f"| {r['name']} | {r.get('visual_notes', '').replace('|', '/')} | {r.get('event_audit', '').replace('|', '/')} |")
    if not observations.get("cases"):
        lines.append("| — | 尚无逐图检查记录 | 自动候选均需核对 |")
    lines += [
        "",
        "只有本轮输入的一次画面序列，不能据此给出多场景质量保证。若视觉拍手次数、轨迹或音频事件明显改变，应先分别判断动作遵从与音频内容，再讨论同步；输入一致只是排除了上一轮明确的题材冲突。",
        "",
    ]
    return lines


def research_sections(out):
    lines = [
        "## 6. 新注意力在新输入上的复测",
        "",
        "从本轮 dit_eager 被排除的完整形状预热中，重新采集第一次全尺寸注意力调用的 4 个头（step 1/block 0），不是重复使用狐狸输入的 QKV。完整头列表与形状见 capture.json；微基准仍以同一 QKV 的 BF16 dense SDPA 为数值参考。",
        "",
        "每项记录首次调用，再同步 CUDA 重复 3 次。Sage3 封装复制会被上游原地修改的 K，复制计入时间；SVG-EAR 复用相同 QKV 的质心，路由成本偏乐观。相对 L2/cosine 仅表示局部注意力误差，不是视频质量或同步分数；峰值包含输入、参考输出及误差计算，不是纯 kernel workspace。",
        "",
        "[本轮捕获信息](research/attention_capture/capture.json)",
        "",
        "| 候选 | 状态 | 三次中位秒数 | 相对 L2 | cosine | 平均实际保留密度 |",
        "|---|---|---:|---:|---:|---:|",
    ]
    ratios = []
    for family in ("sage", "svg", "svg_aggressive"):
        data = read(out / "research" / f"attention_bench_{family}.json")
        for r in data["tests"]:
            if r["status"] == "not_selected":
                continue
            time_text = f"{r['median_s']:.6f}" if "median_s" in r else "—"
            err = f"{r['relative_l2']:.6f}" if "relative_l2" in r else "—"
            cos = f"{r['cosine']:.6f}" if "cosine" in r else "—"
            density = r.get("actual_attention_density")
            den = f"{100 * st.mean(x for head in density for x in head):.2f}%" if density else "—"
            lines.append(f"| {r['name']} | {r['status']} | {time_text} | {err} | {cos} | {den} |")
            if r.get("status") == "complete" and "median_s" in r:
                ratios.append(r)
    base = next(r for r in ratios if r["name"] == "sage2_sparse85")
    lines += ["", "相对于本轮 Sage2 85% 的局部耗时比（小于 1 才是局部更快）：", ""]
    lines += [f"- {r['name']}: {r['median_s'] / base['median_s']:.2f}×。" for r in ratios if r["name"] != "sage2_sparse85"]
    lines += [
        "",
        "SVG-EAR 使用作者 Triton K-means 与 FlashInfer 可变块稀疏注意力，128 个 Q 簇、512 个 K 簇、首次 10 次/后续 2 次聚类迭代；top_p=0.3/0.5/0.8/0.9 是路由阈值，不是对应的稀疏百分比。保留全部块的小形状对照先通过，才运行实际 QKV。",
        "",
        "SVG-EAR 与 Sage3 dense DiT 本轮只做局部 QKV 复测，没有声称生成其完整 DiT 视频。完整视频中 vae_sage3_enabled 只替换视频 VAE 注意力。局部筛选不涵盖全部层、头、去噪步骤或路由参数，不能推出方法在所有 H3 场景下都更慢。",
        "",
        "SLA2 与 SpargeAttention2 涉及适配训练/蒸馏，沿用上一轮“不训练、未取得对应 H3 适配权重就不宣称直接复现”的边界；没有把普通 Sage3 当成 SLA2。LightVAE 使用发布方的预训练模型，本次仅做推理接入。",
        "",
        "### 一手资料与实现版本",
        "",
        "- SLA2: https://arxiv.org/abs/2602.12675",
        "- SpargeAttention2: https://arxiv.org/abs/2602.13515",
        "- SVG-EAR: https://arxiv.org/abs/2603.08982 ，https://github.com/svg-project/Sparse-VideoGen",
        "- SageAttention3: https://arxiv.org/abs/2505.11594 ，https://github.com/thu-ml/SageAttention",
        "- H3 LightVAE: https://github.com/ModelTC/LightVAE ，https://huggingface.co/lightx2v/LightVAE",
        "- OpenCV 连通区域：https://docs.opencv.org/4.x/d3/dc0/group__imgproc__shape.html",
        "- SciPy 峰值检测：https://docs.scipy.org/doc/scipy/reference/generated/scipy.signal.find_peaks.html",
        "- [代码版本](research/shared_implementation/source_versions.json)、[LightVAE 版本](research/shared_implementation/lightvae_source_version.json)、[LightVAE 权重校验](research/shared_implementation/lightvae_checkpoint_verified.json)、[FP32 移植对照](research/shared_implementation/lightvae_mapping_check.json)。",
        "",
        "## 7. 如何使用这些结果",
        "",
        "先并列观看原始 BF16、85% 与 90%，区分是否真正拍手、手部是否稳定、声音是否随可见接触发生；再看视觉投影优化与 LightVAE 组合。需要保留原解码权重时，可参考 sparse90_vision_patch_linear；接受更换预训练解码器时，再比较 sparse90_patch_lightvae 的细节与时间稳定性。",
        "",
        "80/95% 稀疏、3/8 步、audio/video shift 是探索性设置。速度更快或候选事件差值更小，都不能替代完整原声观感和人工事件核对。若某个变体没有明确可见的拍手事件，先记录动作遵从问题，不应把诊断器匹配失败直接称为音画不同步。",
        "",
    ]
    return lines


def make_viewer(rows):
    data = [{"name": r["name"], "src": r["video"], "wall": round(r["wall_s"], 3), "note": r["note"]} for r in rows]
    slots = []
    for selected in ("bf16_29step", "sla85", "sparse90_patch_lightvae"):
        options = "".join(f'<option value="{i}"' + (" selected" if r["name"] == selected else "") + ">" + html.escape(r["name"]) + "</option>" for i, r in enumerate(rows))
        slots.append(
            '<section><select class="pick">' + options + '</select><p class="description"></p><video controls preload="metadata"></video><a class="download" download>下载所选原声视频</a></section>'
        )
    page = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width"><title>H3 一致拍手输入对照</title>
<style>body{font:16px system-ui;margin:24px;background:#111827;color:#e5e7eb}a{color:#93c5fd}button,select{font:inherit;padding:8px;margin:6px}.grid{display:grid;grid-template-columns:repeat(auto-fit,minmax(340px,1fr));gap:18px}video,img{width:100%}.description{min-height:4em;color:#cbd5e1}input{width:80%}li{margin:10px}</style>
<h1>H3：语义一致的拍手输入</h1><p><a href="REPORT.md">完整 Markdown 报告</a> · <a href="inputs/prompt.txt">Prompt</a> · <a href="inputs/first_frame.png">首尾共同参考图</a></p>
<p>同一 prompt、seed 42，单 GPU 0。每栏可切换变体，默认原始 BF16 / 85% / 最终组合。并列播放只是观看辅助，不是音画同步测量；动作相位可能不同。一次仅打开选中栏声音。</p>
<button id="play">从当前时间一起播放</button><button id="pause">全部暂停</button><button id="reset">回到开头</button>
<select id="audio"><option value="0">听左栏</option><option value="1">听中栏</option><option value="2">听右栏</option><option value="-1">静音</option></select>
<p id="status"></p><input id="seek" type="range" min="0" max="15.04" step="0.0416667" value="0"><span id="time">0.00s</span><div class="grid">SLOTS</div>
<h2>事件诊断与全部正式样本</h2><p>自动事件图只显示手部区域合并与音频能量突变候选，不是经验证的语义同步评分。红框前后帧和原声需一起核对。</p><ul>INDEX</ul>
<script>const data=DATA,slots=[...document.querySelectorAll('.grid section')],videos=slots.map(s=>s.querySelector('video')),seek=document.querySelector('#seek'),audio=document.querySelector('#audio');
function mute(){videos.forEach((v,i)=>v.muted=i!==Number(audio.value))}function load(s){const d=data[Number(s.querySelector('.pick').value)],v=s.querySelector('video');v.pause();v.src=d.src;s.querySelector('.description').textContent=d.note+'；请求计时 '+d.wall+' 秒（预热口径见报告）';s.querySelector('.download').href=d.src;mute()}
slots.forEach(s=>{s.querySelector('.pick').onchange=()=>load(s);load(s)});audio.onchange=mute;
document.querySelector('#play').onclick=async()=>{videos.forEach(v=>v.currentTime=Number(seek.value));const r=await Promise.allSettled(videos.map(v=>v.play()));document.querySelector('#status').textContent=r.some(x=>x.status==='rejected')?'部分播放未成功，请用各自播放按钮或本地播放器。':''};
document.querySelector('#pause').onclick=()=>videos.forEach(v=>v.pause());document.querySelector('#reset').onclick=()=>{videos.forEach(v=>{v.pause();v.currentTime=0});seek.value=0;document.querySelector('#time').textContent='0.00s'};
seek.oninput=()=>{videos.forEach(v=>v.currentTime=Number(seek.value));document.querySelector('#time').textContent=Number(seek.value).toFixed(2)+'s'};videos[0].ontimeupdate=()=>{seek.value=videos[0].currentTime;document.querySelector('#time').textContent=videos[0].currentTime.toFixed(2)+'s'};</script></html>"""
    index = "".join(
        f'<li><b>{html.escape(r["name"])}</b>：<a href="{r["video"]}">原声视频</a> · <a href="diagnostics/{r["name"]}/timeline.png">事件轨迹</a> · <a href="diagnostics/{r["name"]}/overview.jpg">抽帧</a> · <a href="runs/{r["name"]}/metrics.json">原始指标</a></li>'
        for r in rows
    )
    return page.replace("SLOTS", "".join(slots)).replace("INDEX", index).replace("DATA", json.dumps(data, ensure_ascii=False))


def package(src, out):
    # Check local report/viewer links; source links in prose remain external.
    for target in re.findall(r'(?:href|src)="([^"]+)"', (out / "compare.html").read_text()):
        assert (out / target).is_file(), target
    for p in out.rglob("*"):
        if p.is_file() and p.suffix in (".py", ".sh", ".json", ".log", ".txt", ".md", ".html", ".patch"):
            text = p.read_text(errors="replace")
            assert not re.search(r"hf_[A-Za-z0-9]{30,}|sk-[A-Za-z0-9_-]{35,}|AKIA[A-Z0-9]{16}|-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----|https?://[^\s/:]+:[^\s/@]+@", text), (
                f"Credential-like content found; inspect privately: {p.name}"
            )
    files = sorted(p for p in out.rglob("*") if p.is_file() and p.name != "manifest.sha256")
    (out / "manifest.sha256").write_text("".join(f"{sha(p)}  {p.relative_to(out).as_posix()}\n" for p in files))
    archive = src / (out.name + ".zip")
    tmp = Path("/tmp") / archive.name
    with zipfile.ZipFile(tmp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as z:
        for p in sorted(out.rglob("*")):
            if p.is_file():
                z.write(p, p.relative_to(src), compress_type=zipfile.ZIP_STORED if p.suffix in (".png", ".jpg", ".mp4") else zipfile.ZIP_DEFLATED)
    with zipfile.ZipFile(tmp) as z:
        assert z.testzip() is None
    digest = sha(tmp)
    partial = archive.with_suffix(".zip.partial")
    shutil.copyfile(tmp, partial)
    assert sha(partial) == digest
    partial.replace(archive)
    archive.with_suffix(".zip.sha256").write_text(digest + "  " + archive.name + "\n")
    result = {
        "archive": str(archive),
        "bytes": archive.stat().st_size,
        "sha256": digest,
        "video_count": len(read(out / "metrics/videos.json")),
        "zip_crc": "pass",
        "copy_sha256": "pass",
        "local_links": "pass",
        "input_hashes": "pass",
    }
    (src / "delivery_validation.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    main()
