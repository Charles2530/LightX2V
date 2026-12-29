"""Score all decoded MP4s. Motion / onset correlation is an exploratory sync proxy."""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path

import cv2
import numpy as np
import torch
from media import audio, frames
from scipy.signal import stft
from transformers import CLIPModel, CLIPProcessor, ClapModel, ClapProcessor

torch.set_grad_enabled(False)
torch.manual_seed(0)
np.random.seed(0)
prev = Path(os.environ["PRE"])
rank = int(sys.argv[1][-1])
out = Path(os.environ["R"]) / "budget"
rows = [r for k in range(2) for r in json.loads((out / f"manifest{k}.json").read_text())]
part = "main" + str(rank)
names = sorted({r["name"] for r in rows})
texts = {r["name"]: r["prompt"].removeprefix("integrated_multimodal_description: ").split(" overall_soundscape: ") for r in rows}

assert (len(names), len(rows)) == (16, 448)
rows = [r for r in rows if r["name"] in names[rank::2]]
assert len(rows) == 224
torch.set_num_threads(6)
clip_dir = prev / "openai/verified"
clap_dir = prev / "laion/verified"
clip = CLIPModel.from_pretrained(clip_dir, local_files_only=True).eval().cuda()
cp = CLIPProcessor.from_pretrained(clip_dir, local_files_only=True)
clap = ClapModel.from_pretrained(clap_dir, local_files_only=True).eval().cuda()
ap = ClapProcessor.from_pretrained(clap_dir, local_files_only=True)


def unit(x):
    return torch.nn.functional.normalize(x.pooler_output.float(), dim=-1)


def text_embeddings(model, proc, part):
    inputs = proc.tokenizer([texts[n][part] for n in names], padding=True, return_tensors="pt").to("cuda")
    return unit(model.get_text_features(**inputs))


tv = text_embeddings(clip, cp, 0)
ta = text_embeddings(clap, ap, 1)


def centered(x):
    x = x.astype(float) - x.mean()
    assert np.linalg.norm(x) > 0
    return x / np.linalg.norm(x)


def temporal(ims, wave):
    gray = [cv2.cvtColor(im, cv2.COLOR_BGR2GRAY) for im in ims]
    motion = np.array([cv2.absdiff(a, b).mean() for a, b in zip(gray, gray[1:])])
    _, time, spectrum = stft(wave, fs=48000, nperseg=960, noverlap=720, boundary=None, padded=False)
    flux = np.maximum(np.diff(np.abs(spectrum), axis=1), 0).sum(axis=0)
    centers = (time[1:] + time[:-1]) / 2
    onset = np.histogram(centers, bins=np.arange(56) / 24, weights=flux)[0]
    return motion, onset, centers[flux.argmax()]


stats = []
traces = {}
features = {}
for row in rows:
    key = row["key"]
    folder = out
    path = folder / (key + ".mp4")
    info = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-show_streams", "-of", "json", str(path)]))
    streams = {s["codec_type"]: s for s in info["streams"]}
    v, a = streams["video"], streams["audio"]
    assert (v["width"], v["height"], v["avg_frame_rate"], int(v["nb_frames"])) == (576, 320, "24/1", 56)
    assert int(a["sample_rate"]) == 32000 and a["channels"] == 2
    assert abs(float(a["start_time"]) - float(v["start_time"])) < 1 / 24
    ims = list(frames(path))
    wave = audio(path)[:112000].copy()
    assert len(ims) == 56 and 109952 <= len(wave) <= 112000 and np.isfinite(wave).all()
    sample = [cv2.cvtColor(ims[i], cv2.COLOR_BGR2RGB) for i in np.linspace(0, 55, 12).round().astype(int)]
    x = cp(images=sample, return_tensors="pt").to("cuda")
    y = ap.feature_extractor(wave, sampling_rate=48000, return_tensors="pt", padding="repeatpad", truncation="rand_trunc").to("cuda")
    i = names.index(row["name"])
    embedding = unit(clip.get_image_features(**x))
    sound_embedding = unit(clap.get_audio_features(**y))[0]
    visual = (embedding @ tv[i]).mean().item()
    sound = (sound_embedding @ ta[i]).item()
    features[key + "_v"] = embedding.mean(0).cpu().numpy()
    features[key + "_a"] = sound_embedding.cpu().numpy()
    edge = np.mean([cv2.Laplacian(cv2.cvtColor(im, cv2.COLOR_RGB2GRAY), cv2.CV_32F).var() for im in sample])
    power = np.abs(np.fft.rfft(wave)) ** 2
    frequencies = np.fft.rfftfreq(len(wave), 1 / 48000)
    centroid = np.average(frequencies, weights=power)
    high_band = power[frequencies >= 4000].sum() / power.sum()
    motion, onset, peak_time = temporal(ims, wave)
    traces[key] = np.stack([motion, onset])
    stats.append(
        dict(
            key=key,
            steps=row["nfe"],
            edge=float(edge),
            centroid=centroid,
            high_band=high_band,
            name=row["name"],
            seed=row["seed"],
            method=row["method"],
            clip=visual,
            clap=sound,
            motion=motion.mean(),
            rms_db=10 * np.log10(np.mean(wave**2)),
            peak_s=peak_time,
            audio_s=float(a["duration"]),
            video_s=float(v["duration"]),
        )
    )
    print(key, visual, sound)

np.savez(out / f"traces{part}.npz", **traces)
np.savez(out / f"features{part}.npz", **features)
with (out / f"metrics{part}.csv").open("w", newline="") as f:
    writer = csv.DictWriter(f, fieldnames=list(stats[0]))
    writer.writeheader()
    writer.writerows(stats)
