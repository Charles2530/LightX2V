"""Uncertainty statistics with explicit H3 temporal support and channel trace variance."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import torch

WORK = Path(__file__).resolve().parent


def gray(path):
    meta = json.loads(subprocess.check_output(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries", "stream=width,height", "-of", "json", str(path)]))["streams"][0]
    raw = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-f", "rawvideo", "-pix_fmt", "gray", "-threads", "2", "-"])
    return np.frombuffer(raw, np.uint8).reshape(-1, meta["height"], meta["width"])


def aligned_difference(x, y, frames):
    n, h, w = x.shape
    per = np.abs(x.astype(np.float32) - y.astype(np.float32)).reshape(n, h // 32, 32, w // 32, 32).mean((2, 4))
    spans = np.resize(np.array([1, 4, 4, 4, 4]), frames)
    assert spans.sum() == n
    starts = np.r_[0, np.cumsum(spans)]
    return np.stack([per[starts[t] : starts[t + 1]].mean(0) for t in range(frames)])


def regions(id_, shape):
    t, h, w = shape
    yy, xx = np.meshgrid((np.arange(h) + 0.5) / h, (np.arange(w) + 0.5) / w, indexing="ij")
    r = np.full((h, w), "other", dtype="<U16")

    def box(name, x1, y1, x2, y2):
        r[(xx >= x1) & (xx < x2) & (yy >= y1) & (yy < y2)] = name

    box("background", 0, 0, 0.24, 1)
    box("background", 0.8, 0, 1, 1)
    if id_ == "T04_TEXT":
        box("text", 0.27, 0.025, 0.66, 0.18)
        box("text", 0.43, 0.31, 0.65, 0.49)
    if id_ == "I02_FACE":
        box("face", 0.37, 0.20, 0.65, 0.73)
        box("mouth", 0.425, 0.51, 0.54, 0.66)
    if id_ == "F01_CLAP":
        box("hands", 0.35, 0.13, 0.65, 0.72)
    return np.broadcast_to(r, (t, h, w)).copy()


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ids", nargs="+", default=["T04_TEXT", "I02_FACE", "F01_CLAP"])
    p.add_argument("--mode", default="full")
    a = p.parse_args()
    out = WORK / "analysis"
    out.mkdir(exist_ok=True)
    records = []
    for id_ in a.ids:
        folder = WORK / id_
        pack = torch.load(folder / "dense_drafts.pt", map_location="cpu", weights_only=True)
        g = pack["geometry"]
        cv = g["num_condition_video_rows"]
        shape = (g["num_latent_frames"], g["latent_height"] // 2, g["latent_width"] // 2)
        final = pack["snapshots"][-1]["video"][cv:].float()
        den = float(final.norm(dim=1).median().square())
        vs = []
        for k in [1, 2, 3]:
            paths = sorted(folder.glob(f"{a.mode}_k{k}_b*.pt"))
            assert len(paths) == 8, (id_, k, len(paths))
            vals = torch.stack([torch.load(f, map_location="cpu", weights_only=True)["video"][cv:].double() for f in paths])
            v = vals.var(dim=0, unbiased=True).sum(dim=1).numpy().reshape(shape) / den
            vs.append(v)
        ims = [gray(folder / f"step_{k}.mp4") for k in [2, 3, 4]]
        d23 = aligned_difference(ims[0], ims[1], shape[0])
        d34 = aligned_difference(ims[1], ims[2], shape[0])
        reg = regions(id_, shape)
        v2 = vs[1]

        # Rank disagreements are comparable without equating variance with intensity units.
        def rank(x):
            from scipy.stats import rankdata

            return rankdata(x.ravel()).reshape(x.shape) / x.size

        rv, rd = rank(v2), rank(d23)
        large_d_small_v = (rd >= 0.75) & (rv <= 0.25)
        small_d_large_v = (rd <= 0.25) & (rv >= 0.75)
        row = dict(
            id=id_,
            shape=shape,
            n=8,
            normalizer_median_l2_squared=den,
            variance_definition="unbiased trace covariance / median dense-final L2 norm squared",
            pearson_v2_d23=float(np.corrcoef(v2.ravel(), d23.ravel())[0, 1]),
            mean_variance=[float(v.mean()) for v in vs],
            large_d_small_v_fraction=float(large_d_small_v.mean()),
            small_d_large_v_fraction=float(small_d_large_v.mean()),
            regions={},
        )
        for region in np.unique(reg):
            m = reg == region
            row["regions"][region] = dict(
                tokens=int(m.sum()),
                v2=float(v2[m].mean()),
                d23=float(d23[m].mean()),
                d34=float(d34[m].mean()),
                large_d_small_v_fraction=float(large_d_small_v[m].mean()),
                small_d_large_v_fraction=float(small_d_large_v[m].mean()),
            )
        np.savez_compressed(out / f"{id_}_uncertainty.npz", v1=vs[0], v2=v2, v3=vs[2], d23=d23, d34=d34, regions=reg, large_d_small_v=large_d_small_v, small_d_large_v=small_d_large_v)
        records.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    (out / "uncertainty.json").write_text(json.dumps(records, ensure_ascii=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
