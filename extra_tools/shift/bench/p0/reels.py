"""Export paired native-resolution clips with the original stereo sound."""

import json
import subprocess
import sys

import cv2
import numpy as np
from data import metadata, root, save

LABELS = {"A": "Euler", "A2": "Phys-AB2", "W": "Weight only", "CAB": "CAB-2", "Last": "SI + Pure Last", "Ref": "200 Ref"}
order = ("A", "A2", "W", "CAB", "Last", "Ref")


def waveform(path):
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-threads", "1", "-i", str(path), "-ar", "48000", "-ac", "2", "-f", "f32le", "-"])
    return np.frombuffer(raw, dtype="<f4").reshape(-1, 2)


def source_wave(path):
    wave = waveform(path)
    # AAC padding may decode a few samples beyond the video duration.
    assert abs(len(wave) - 112000) < 2000
    wave = wave[:112000]
    return np.pad(wave, ((0, 112000 - len(wave)), (0, 0)))


def reel(seed, n, meta):
    folder, rec = meta[seed, n, "Last"]
    key = f"{rec['name']}_{seed}_n{n}"
    audio = root / (key + ".pcm")
    temp = root / (key + ".video.mp4")
    target = root / (key + ".mp4")
    cmd = [
        "ffmpeg",
        "-y",
        "-v",
        "error",
        "-f",
        "rawvideo",
        "-s",
        "576x364",
        "-r",
        "24",
        "-pix_fmt",
        "bgr24",
        "-i",
        "pipe:0",
        "-c:v",
        "libx264",
        "-crf",
        "12",
        "-preset",
        "fast",
        "-threads",
        "3",
        "-pix_fmt",
        "yuv420p",
        str(temp),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    strips = []
    paths = []
    with audio.open("wb") as wav:
        for m in order:
            where, row = meta[seed, 200 if m == "Ref" else n, m]
            path = where / f"budget/{row['key']}.mp4"
            wave = source_wave(path)
            assert wave.shape == (112000, 2)
            wav.write(wave.astype("<f4").tobytes())
            paths.append(path)
            title = np.full((44, 576, 3), (34, 28, 24), np.uint8)
            cv2.putText(title, f"{rec['name']} / {seed} / {n} steps", (8, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.57, (245, 245, 245), 1, cv2.LINE_AA)
            cv2.putText(title, LABELS[m], (360, 29), cv2.FONT_HERSHEY_SIMPLEX, 0.62, (173, 240, 108), 2, cv2.LINE_AA)
            cap = cv2.VideoCapture(str(path))
            thumbs = []
            for i in range(56):
                ok, frame = cap.read()
                assert ok and frame.shape == (320, 576, 3)
                proc.stdin.write(title.tobytes())
                proc.stdin.write(frame.tobytes())
                if i in (0, 14, 28, 41, 55):
                    thumbs.append(cv2.resize(frame, (288, 160), interpolation=cv2.INTER_AREA))
            assert not cap.read()[0]
            cap.release()
            strip = np.hstack(thumbs)
            cv2.putText(strip, LABELS[m], (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.65, (255, 255, 255), 2, cv2.LINE_AA)
            strips.append(strip)
    proc.stdin.close()
    assert proc.wait() == 0
    subprocess.run(
        [
            "ffmpeg",
            "-y",
            "-v",
            "error",
            "-i",
            str(temp),
            "-f",
            "f32le",
            "-ar",
            "48000",
            "-ac",
            "2",
            "-i",
            str(audio),
            "-c:v",
            "copy",
            "-af",
            "volume=-2dB",
            "-c:a",
            "aac",
            "-b:a",
            "512k",
            "-movflags",
            "+faststart",
            str(target),
        ],
        check=True,
    )
    info = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(target)]))
    v, a = info["streams"]
    assert int(v["nb_frames"]) == 336 and a["channels"] == 2 and abs(float(a["duration"]) - 14) < 0.002
    cv2.imwrite(str(root / (key + ".jpg")), np.vstack(strips), [cv2.IMWRITE_JPEG_QUALITY, 96])
    temp.unlink()
    audio.unlink()
    wave = waveform(target)
    checks = []
    for i, (m, p) in enumerate(zip(order, paths)):
        orig = source_wave(p)
        new = wave[i * 112000 : (i + 1) * 112000]
        cos = float(np.sum(orig.astype(float) * new) / (np.linalg.norm(orig.astype(float)) * np.linalg.norm(new.astype(float))))
        assert cos > 0.95 and np.abs(new).max() < 1
        checks.append(dict(reel=target.name, method=m, cosine=cos, peak=float(np.abs(new).max())))
    return checks


if __name__ == "__main__":
    cv2.setNumThreads(1)
    meta = metadata()
    selected = [tuple(map(int, s.split(":"))) for s in sys.argv[1:]]
    assert len(selected) in (2, 3)
    (root / "clips.json").write_text(json.dumps(selected))
    audit = [r for seed, n in selected for r in reel(seed, n, meta)]
    save("reel_audio.csv", audit)
    print("PASS reels", selected, "min waveform cosine", min(r["cosine"] for r in audit))
