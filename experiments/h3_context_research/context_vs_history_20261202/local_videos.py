"""Full-duration regional A/B/C comparisons with original scene audio."""

import subprocess

from common import ROI, SCENES, WORK, write

out = WORK / "videos"
out.mkdir(exist_ok=True)
manifest = []
for scene in SCENES:
    name, (x1, y1, x2, y2) = ROI[scene]
    x = int(x1 * 1344) // 2 * 2
    y = int(y1 * 768) // 2 * 2
    w = (int(x2 * 1344) - x) // 2 * 2
    h = (int(y2 * 768) - y) // 2 * 2
    groups = [(f"replay_k{k}", [f"replay_k{k}_A", f"replay_k{k}_B", f"replay_k{k}_C"]) for k in [2, 3]]
    groups += [("online_fixed", ["A_matched", "B_matched", "C_matched"])]
    for tag, methods in groups:
        inputs = [WORK / "jobs" / scene / m / "video.mp4" for m in methods]
        if not all(p.exists() for p in inputs):
            continue
        dest = out / f"{scene}_{tag}_{name}_ABC.mp4"
        if not dest.exists():
            command = ["ffmpeg", "-v", "error", "-y"]
            for p in inputs:
                command += ["-i", str(p)]
            filters = []
            for i, label in enumerate(["A direct", "B own history", "C context"]):
                filters.append(f"[{i}:v]crop={w}:{h}:{x}:{y},scale=384:-2,drawtext=text={label!r}:x=8:y=8:fontsize=20:fontcolor=white:box=1:boxcolor=black@0.6[v{i}]")
            filters.append("[v0][v1][v2]hstack=inputs=3[out]")
            command += ["-filter_complex", ";".join(filters), "-map", "[out]", "-map", "0:a:0", "-c:v", "libx264", "-preset", "ultrafast", "-crf", "20", "-c:a", "aac", str(dest)]
            subprocess.run(command, check=True)
        subprocess.run(["ffmpeg", "-v", "error", "-xerror", "-i", str(dest), "-f", "null", "-"], check=True)
        manifest.append(
            {
                "scene": scene,
                "region": name,
                "methods": methods,
                "path": str(dest),
                "classification": "oracle replay" if tag.startswith("replay") else "controlled real inference",
                "full_duration": True,
                "audio": "same scene original, first column audio",
            }
        )
write(out / "manifest.json", manifest)
