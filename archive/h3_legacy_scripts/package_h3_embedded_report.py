"""Package the existing H3 evidence with videos embedded in Markdown tables."""

import argparse
import csv
import hashlib
import html
import json
import re
import shutil
import sys
import zipfile
from html.parser import HTMLParser
from pathlib import Path
from urllib.parse import unquote, urlsplit

sys.path.insert(0, "/tmp/h3_report_markdown_runtime")
from markdown_it import MarkdownIt

ROOT = Path("/mnt/afs_1/charles/experiments/minimax_h3/consistent_20261022")
SOURCE = ROOT / "MiniMax_H3_consistent_inputs_20261022"
OUT = ROOT / "MiniMax_H3_embedded_video_report_20261022"


def sha(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class MediaParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.paths = []
        self.videos = []
        self.cell_depth = 0

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "td":
            self.cell_depth += 1
        for key in ("src", "href", "poster"):
            if attrs.get(key):
                self.paths.append(attrs[key])
        if tag == "video":
            assert self.cell_depth > 0, "Embedded video must remain inside its table cell"
            assert "controls" in attrs and attrs.get("preload") == "none"
            self.videos.append(attrs["src"])

    def handle_endtag(self, tag):
        if tag == "td":
            self.cell_depth -= 1


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--effects", type=Path)
    parser.add_argument("--output-name", default=OUT.name)
    args = parser.parse_args()
    assert Path(args.output_name).name == args.output_name
    output = ROOT / args.output_name
    package(output, args.effects)


def package(OUT, effects_path=None):
    assert not OUT.exists(), f"Preserve existing delivery: {OUT}"
    shutil.copytree(SOURCE, OUT)
    effects = json.loads(effects_path.read_text()) if effects_path else None
    if effects:
        add_effects(OUT, effects)
    renderer = MarkdownIt("commonmark", {"html": True}).enable("table")
    checked = {}
    for name in ("REPORT.md", "VIDEO_COMPARISON.md"):
        source = (OUT / name).read_text()

        def embed(match):
            path = html.escape(match.group(1), quote=True)
            return f'<video controls preload="none" playsinline width="360" style="max-width:100%;height:auto" src="{path}"><a href="{path}">播放完整原声视频</a></video>'

        source, count = re.subn(r"\[播放完整视频\]\(([^)]+\.mp4)\)", embed, source)
        assert count == 24, (name, count)
        source = re.sub(
            r"按用户最新偏好，以完整原声视频为主要效果样本，[^\n]+",
            "下表每列一个配置，单元格内嵌完整原声视频播放器。视频、图片和报告均使用包内相对路径；请先完整解压，保持目录结构。Markdown 阅读器需要允许 HTML 视频标签。若阅读器不显示播放器，可打开同目录的 REPORT.html；需要三栏同时播放时可打开 compare.html。",
            source,
        )
        source = source.replace(
            "输入图、模型配置、脚本、关键源代码快照、原始日志、计时、事件候选 CSV 与图片均随包提供。",
            "输入图、完整原声视频、模型配置、脚本、关键源代码快照、原始日志、计时、事件候选 CSV 与图片均随包提供。Markdown 表格通过 HTML video 标签嵌入视频，路径均相对于本文件。",
        )
        (OUT / name).write_text(source)
        body = renderer.render(source)
        parser = MediaParser()
        parser.feed(body)
        assert len(parser.videos) == count
        expected = {r["video"] for r in json.loads((OUT / "metrics/summary.json").read_text())}
        assert set(parser.videos) == expected
        for target in parser.paths:
            if urlsplit(target).scheme or target.startswith("#"):
                continue
            path = unquote(urlsplit(target).path)
            assert (OUT / path).is_file(), (name, target)
            assert (OUT / path).resolve().is_relative_to(OUT.resolve()), target
        page = (
            """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width"><title>MiniMax-H3 完整视频实验报告</title>
<style>body{font:16px/1.7 system-ui,sans-serif;max-width:1500px;margin:24px auto;padding:0 20px;color:#1f2937}table{display:block;max-width:100%;overflow-x:auto;border-collapse:collapse;margin:16px 0}td,th{border:1px solid #cbd5e1;padding:10px;vertical-align:top}th{background:#e2e8f0}video{min-width:260px;background:#111827}img{max-width:100%;height:auto}pre{overflow:auto;background:#f1f5f9;padding:16px}a{color:#0369a1}h2{margin-top:2em}</style>
</head><body>"""
            + body
            + """<script>
document.querySelectorAll('video').forEach(v=>v.addEventListener('play',()=>{
document.querySelectorAll('video').forEach(other=>{if(other!==v&&!other.paused)other.pause()});
}));</script></body></html>"""
        )
        (OUT / Path(name).with_suffix(".html")).write_text(page)
        checked[name] = {"embedded_players": count, "unique_formal_videos": len(expected), "players_inside_table_cells": True, "all_local_references_exist": True}

    (OUT / "README.txt").write_text(
        "先完整解压本 ZIP，保持目录结构。\n"
        "REPORT.md：完整 Markdown 报告，表格已直接嵌入 21 组完整原声视频（24 个播放器，部分配置重复用于对照）。\n"
        "REPORT.html：同一 Markdown 渲染出的离线报告，浏览器可直接显示视频控件。\n"
        "compare.html：可选择三组并排播放的对照页。\n"
        "视频位于 videos/，图片位于 images/、inputs/、diagnostics/。所有展示媒体均为包内相对路径，无需联网。\n"
        "Markdown 阅读器若过滤 HTML video 标签，请使用 REPORT.html；不要只复制 Markdown 文件而遗漏资源目录。\n"
        "50 个 MP4 包含正式重复、排除的预热和参考制作视频，并非 50 个独立质量样本。\n"
    )
    shutil.copy2(Path(__file__), OUT / "scripts" / Path(__file__).name)
    # Media are unchanged from the previously decoded and verified originals.
    for record in json.loads((OUT / "metrics/videos.json").read_text()):
        assert sha(OUT / record["path"]) == record["sha256"], record["path"]
    (OUT / "embedded_report_validation.json").write_text(
        json.dumps(
            {
                "documents": checked,
                "video_files_verified": 50,
                "markdown_renderer": "markdown-it-py 3.0.0, CommonMark + tables + HTML",
                "browser_playback_test": "not performed; controls and local media references checked",
            },
            ensure_ascii=False,
            indent=2,
        )
        + "\n"
    )
    files = sorted(p for p in OUT.rglob("*") if p.is_file() and p.name != "manifest.sha256")
    (OUT / "manifest.sha256").write_text("".join(f"{sha(p)}  {p.relative_to(OUT).as_posix()}\n" for p in files))
    archive = ROOT / (OUT.name + ".zip")
    temp = Path("/tmp") / archive.name
    with zipfile.ZipFile(temp, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=3) as zipped:
        for path in sorted(OUT.rglob("*")):
            if path.is_file():
                zipped.write(path, path.relative_to(ROOT), compress_type=(zipfile.ZIP_STORED if path.suffix in (".mp4", ".png", ".jpg") else zipfile.ZIP_DEFLATED))
    with zipfile.ZipFile(temp) as zipped:
        assert zipped.testzip() is None
        names = set(zipped.namelist())
        for name in ("REPORT.md", "VIDEO_COMPARISON.md"):
            text = zipped.read(OUT.name + "/" + name).decode()
            targets = re.findall(r'(?:src|poster)="([^"]+)"', text)
            targets += re.findall(r"!\[[^\]]*\]\(([^)]+)\)", text)
            for target in targets:
                assert OUT.name + "/" + html.unescape(target) in names, target
    digest = sha(temp)
    partial = archive.with_suffix(".zip.partial")
    shutil.copyfile(temp, partial)
    assert sha(partial) == digest
    partial.replace(archive)
    archive.with_suffix(".zip.sha256").write_text(digest + "  " + archive.name + "\n")
    print(
        json.dumps(
            {"archive": str(archive), "report": str(OUT / "REPORT.md"), "bytes": archive.stat().st_size, "sha256": digest, "zip_crc": "pass", "packaged_media_paths": "pass", "documents": checked},
            ensure_ascii=False,
            indent=2,
        ),
        flush=True,
    )


def add_effects(out, data):
    rows = json.loads((out / "metrics/summary.json").read_text())
    events = {r["name"]: r for r in json.loads((out / "metrics/event_diagnostics.json").read_text())}
    effects = {r["name"]: r["effect"] for r in data["cases"]}
    assert len(effects) == 21 and set(effects) == {r["name"] for r in rows}
    (out / "sample_effects.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
    headers = [
        "变体",
        "次数",
        "请求均值 / 范围（秒）",
        "DiT",
        "条件编码",
        "视频 VAE",
        "原声样本",
        "实验配置说明",
        "实验效果",
        "视觉 / 声峰候选",
        "匹配数",
        "未配视觉 / 音频",
        "配对中位绝对差 ms（探索性）",
        "轨迹与候选帧",
    ]
    table = ["| " + " | ".join(headers) + " |", "| " + " | ".join(["---"] * len(headers)) + " |"]
    for r in rows:
        name = r["name"]
        e = events[name]
        pages = sorted((out / "diagnostics" / name).glob("visual_events_*.jpg"))
        links = [f"[轨迹](diagnostics/{name}/timeline.png)", f"[概览](diagnostics/{name}/overview.jpg)"]
        links += [f"[事件页{i + 1}](diagnostics/{name}/{p.name})" for i, p in enumerate(pages)]
        values = [
            name,
            str(r["n"]),
            f"{r['wall_s']:.3f} / {r['wall_min_s']:.3f}–{r['wall_max_s']:.3f}",
            f"{r['dit_s']:.3f}",
            f"{r['text_s']:.3f}",
            f"{r['video_vae_s']:.3f}",
            f"[视频]({r['video']}) / [指标](runs/{name}/metrics.json)",
            r["note"],
            effects[name],
            f"{len(e['visual_event_times_s'])} / {len(e['audio_event_times_s'])}",
            str(len(e["matches"])),
            f"{len(e['unmatched_visual_indices'])} / {len(e['unmatched_audio_indices'])}",
            "—" if e["median_abs_lag_ms"] is None else f"{e['median_abs_lag_ms']:.1f}",
            " · ".join(links),
        ]
        assert all("|" not in v and "\n" not in v for v in values)
        table.append("| " + " | ".join(values) + " |")
    report = (out / "REPORT.md").read_text()
    start = report.index("| 变体 | 次数 |")
    end = report.index("\n\n", start)
    report = report[:start] + data["scope_note"] + "\n\n" + "\n".join(table) + report[end:]
    (out / "REPORT.md").write_text(report)
    for filename in ("REPORT.md", "VIDEO_COMPARISON.md"):
        text = (out / filename).read_text()
        lines = text.splitlines()
        current = []
        updated = []
        for line in lines:
            if line.startswith("| 项目 |"):
                current = [x.strip() for x in line.strip("|").split("|")][1:]
            updated.append(line)
            if line.startswith("| 配置区别 |"):
                assert len(current) == 3
                updated.append("| 实验效果（画面初筛） | " + " | ".join(effects[n] for n in current) + " |")
        (out / filename).write_text("\n".join(updated) + "\n")
    effect_md = "# 实验效果列补充\n\n" + data["scope_note"] + "\n\n| 变体 | 实验效果 |\n|---|---|\n"
    effect_md += "".join(f"| {r['name']} | {effects[r['name']]} |\n" for r in rows)
    (out / "SAMPLE_EFFECTS.md").write_text(effect_md)
    with (out / "SAMPLE_EFFECTS.tsv").open("w", newline="") as stream:
        writer = csv.writer(stream, delimiter="\t")
        writer.writerow(["变体", "实验效果"])
        writer.writerows((r["name"], effects[r["name"]]) for r in rows)


if __name__ == "__main__":
    main()
