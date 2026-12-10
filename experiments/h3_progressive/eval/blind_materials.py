"""Render independent randomized AV files and silent side-by-side GSB pairs."""

import argparse
import csv
import hashlib
import random
import shutil
import subprocess
from pathlib import Path


def build_pair(a, b, out, pair_id, rng, key):
    folder = out / "pairs" / pair_id
    folder.mkdir(parents=True, exist_ok=True)
    values = [("baseline", Path(a)), ("candidate", Path(b))]
    rng.shuffle(values)
    for label, (role, path) in zip(["A", "B"], values):
        shutil.copyfile(path, folder / f"{label}.mp4")
        key.append({"pair_id": pair_id, "label": label, "role": role, "source": str(path)})
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-i",
            str(folder / "A.mp4"),
            "-i",
            str(folder / "B.mp4"),
            "-filter_complex_threads",
            "1",
            "-filter_complex",
            "[0:v]scale=672:384[a];[1:v]scale=672:384[b];[a][b]hstack=inputs=2[v]",
            "-map",
            "[v]",
            "-an",
            "-c:v",
            "libx264",
            "-threads",
            "2",
            "-preset",
            "ultrafast",
            "-crf",
            "23",
            "-y",
            str(folder / "side_by_side_silent.mp4"),
        ],
        check=True,
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--baseline", type=Path, required=True)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.baseline.resolve() == args.candidate.resolve():
        raise ValueError("Use a real second baseline repeat or a distinct method, not the same file as both A and B")
    args.output.mkdir(parents=True, exist_ok=False)
    rng = random.SystemRandom()
    key = []
    pairs = []
    for a in sorted(args.baseline.glob("*/seed_*/video.mp4")):
        relative = a.relative_to(args.baseline)
        b = args.candidate / relative
        if not b.exists():
            continue
        pair_id = hashlib.sha256(str(relative).encode()).hexdigest()[:12]
        build_pair(a, b, args.output, pair_id, rng, key)
        pairs.append(pair_id)
    with (args.output / "gsb_form.csv").open("w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["pair_id", "画质 G/S/B", "音频 G/S/B", "同步 G/S/B", "备注"])
        writer.writerows([[p, "", "", "", ""] for p in pairs])
    # Keep the key outside the review materials tree.
    secret = args.output.parent / "blind_keys"
    secret.mkdir(exist_ok=True)
    with (secret / (args.output.name + "_blind_key.csv")).open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=["pair_id", "label", "role", "source"])
        w.writeheader()
        w.writerows(key)
    print("Blind pairs", len(pairs), "key stored separately")


if __name__ == "__main__":
    main()


def contact_sheets(config_roots, output):
    """8 time points per prompt; each config/seed is one labeled row."""
    import cv2
    import numpy as np
    from PIL import Image, ImageDraw

    ids = sorted({p.name for root in config_roots.values() for p in root.iterdir() if p.is_dir() and list(p.glob("seed_*/video.mp4"))})
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    for pid in ids:
        tiles = []
        for name, root in config_roots.items():
            for path in sorted((root / pid).glob("seed_*/video.mp4")):
                cap = cv2.VideoCapture(str(path))
                count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
                frames = []
                for index in np.linspace(0, count - 1, 8).astype(int):
                    cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
                    ok, image = cap.read()
                    if not ok:
                        raise ValueError((path, index))
                    frames.append(cv2.cvtColor(cv2.resize(image, (224, 128)), cv2.COLOR_BGR2RGB))
                cap.release()
                row = Image.new("RGB", (224 * 8, 152), "white")
                draw = ImageDraw.Draw(row)
                draw.text((4, 3), f"{pid} {name} {path.parent.name}", fill="black")
                for i, frame in enumerate(frames):
                    row.paste(Image.fromarray(frame), (i * 224, 24))
                tiles.append(row)
        sheet = Image.new("RGB", (224 * 8, 152 * len(tiles)), "white")
        for i, row in enumerate(tiles):
            sheet.paste(row, (0, i * 152))
        sheet.save(output / f"{pid}.png")
