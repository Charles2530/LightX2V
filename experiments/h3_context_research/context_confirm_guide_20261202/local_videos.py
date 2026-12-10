"""Full-duration matched local comparison videos with per-method soundtrack retained separately."""

import subprocess

from common import ROI, SPLITS, WORK, write


def main():
    out = WORK / "videos"
    out.mkdir(exist_ok=True)
    rows = []
    for scene in ["I02_FACE", "F01_CLAP", *SPLITS["test"]]:
        key = scene + "_seed0"
        region, coords = ROI[scene]
        x, y, x2, y2 = [int(v * s) // 2 * 2 for v, s in zip(coords, [1344, 768, 1344, 768])]
        w = x2 - x
        h = y2 - y
        if scene in ["I02_FACE", "F01_CLAP"]:
            groups = [
                ("first_fixed", ["dense", "first_A0", "first_A2_local025", "first_A3", "first_A4"]),
                ("draft3", ["dense", "draft3_C0", "draft3_C1", "draft3_C2", "draft3_B1"]),
                ("closed", ["dense", "HHH", "freeze", "first", "guide", "joint"]),
            ]
        else:
            groups = [
                ("closed", ["dense", "freeze", "first", "guide", "joint"]),
                ("speed", ["dense", "HHH", "freeze"]),
                ("first_fixed", ["dense", "first_fixed_A0", "first_fixed_A2_local025", "first_fixed_A3", "first_fixed_A4"]),
            ]
        for name, tags in groups:
            inputs = [WORK / "jobs" / key / tag / "video.mp4" for tag in tags]
            if not all(p.exists() for p in inputs):
                continue
            dst = out / f"{key}_{name}_{region}.mp4"
            if not dst.exists():
                cmd = ["ffmpeg", "-v", "error", "-y", "-filter_complex_threads", "2"]
                for path in inputs:
                    cmd += ["-threads", "2", "-i", str(path)]
                filters = []
                for index, tag in enumerate(tags):
                    filters.append(f"[{index}:v]crop={w}:{h}:{x}:{y},scale=320:-2,drawtext=text='{tag}':x=5:y=5:fontsize=15:fontcolor=white:box=1:boxcolor=black@0.6[v{index}]")
                filters.append("".join(f"[v{i}]" for i in range(len(tags))) + f"hstack=inputs={len(tags)}[out]")
                cmd += ["-filter_complex", ";".join(filters), "-map", "[out]", "-map", "0:a:0?", "-c:v", "libx264", "-threads", "4", "-preset", "ultrafast", "-crf", "22", "-c:a", "aac", str(dst)]
                subprocess.run(cmd, check=True)
            rows.append(
                dict(
                    scene=scene,
                    seed=0,
                    region=region,
                    methods=tags,
                    path=str(dst),
                    full_duration=True,
                    audio="first column audio in composite; each separate original has own full soundtrack",
                    classification="oracle replay" if name == "first_fixed" else ("paired draft3 analysis" if name == "draft3" else "real inference"),
                )
            )
    write(out / "manifest.json", rows)
    print("LOCAL_VIDEOS", len(rows), flush=True)


if __name__ == "__main__":
    main()
