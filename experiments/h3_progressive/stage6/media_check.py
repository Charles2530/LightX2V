"""Decode every generated MP4 through ffmpeg, including complete AV streams."""

import argparse
import csv
import json
import subprocess
from pathlib import Path


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, required=True)
    a = p.parse_args()
    output = a.source / "media_validation.json"
    prior = json.loads(output.read_text()) if output.exists() else []
    done = {r["path"]: r for r in prior if r["decode_ok"]}
    rows = []
    for video in sorted(a.source.rglob("*.mp4")):
        if "/assets/" in str(video):
            continue
        path = str(video.resolve())
        if path in done and done[path]["bytes"] == video.stat().st_size:
            rows.append(done[path])
            continue
        info = subprocess.run(["ffprobe", "-v", "error", "-show_streams", "-show_format", "-of", "json", path], capture_output=True, text=True, timeout=60)
        data = json.loads(info.stdout) if info.returncode == 0 else {}
        types = {r["codec_type"] for r in data.get("streams", [])}
        result = subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-threads", "2", "-i", path, "-map", "0:v:0", "-map", "0:a:0", "-f", "null", "-"], capture_output=True, text=True, timeout=180)
        row = dict(
            path=path,
            bytes=video.stat().st_size,
            decode_ok=info.returncode == result.returncode == 0 and types >= {"video", "audio"},
            returncode=result.returncode,
            error=result.stderr,
            streams=data.get("streams", []),
            duration_s=data.get("format", {}).get("duration"),
        )
        metrics = video.parent / "metrics.json"
        if metrics.exists():
            m = json.loads(metrics.read_text())
            row.update(prompt=m["id"], variant=m["variant"], gpus=m["sp"], seed=m["seed"], warmup=m["warmup"])
        elif video.name.startswith("profile_rank"):
            row.update(prompt=video.parent.name, variant=video.parent.parent.name, gpus=2, seed=0, warmup=False, diagnostic=True)
        rows.append(row)
        output.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
        print("DECODE", row.get("prompt"), row.get("variant"), row["decode_ok"], path, flush=True)
    output.write_text(json.dumps(rows, ensure_ascii=False, indent=2) + "\n")
    with (a.source / "video_manifest.csv").open("w") as stream:
        fields = ["prompt", "variant", "gpus", "seed", "warmup", "duration_s", "decode_ok", "path"]
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(rows)
    assert rows and all(r["decode_ok"] for r in rows)


if __name__ == "__main__":
    main()
