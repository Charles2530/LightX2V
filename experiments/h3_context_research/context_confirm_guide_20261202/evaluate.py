"""CPU quality and paired pixel errors for saved oracle-analysis videos."""

import argparse
import concurrent.futures
import json
import os
import sys
import time

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from common import ROI, ROOT, WORK, csv_rows, write

sys.path.insert(0, str(ROOT / "runtime/h3_eval/overlay"))


def initialize():
    if os.environ.get("H3_MINIMAL_MUSIQ"):
        from musiq_loader import load_class

        MUSIQ = load_class()
    else:
        from pyiqa.archs.musiq_arch import MUSIQ

    global MODEL
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.set_grad_enabled(False)
    cv2.setNumThreads(1)
    MODEL = MUSIQ(pretrained_model_path="/mnt/afs_1/charles/models/vbench_cache/pyiqa_model/musiq_spaq_ckpt-358bb6af.pth").eval().requires_grad_(False).to(os.environ.get("H3_QUALITY_DEVICE", "cpu"))


def iqa(image, global_image):
    x = torch.from_numpy(cv2.cvtColor(image, cv2.COLOR_BGR2RGB).copy()).permute(2, 0, 1)[None].float() / 255
    h, w = image.shape[:2]
    if global_image:
        x = F.interpolate(x, size=(293, 512), mode="bilinear", align_corners=False)
    elif max(h, w) > 512:
        x = F.interpolate(
            x,
            size=(round(h * 512 / max(h, w)), round(w * 512 / max(h, w))),
            mode="bilinear",
            align_corners=False,
        )
    return float(MODEL(x.to(next(MODEL.parameters()).device)))


def measure(path):
    folder = path.parent
    meta = json.loads((folder / "job.json").read_text())
    scene = meta["scene"]
    geometry = json.loads((WORK / "quality_data" / scene / "geometry.json").read_text())
    shape = (geometry["num_latent_frames"], 24, 42)
    _, (x1, y1, x2, y2) = ROI[scene]
    box = (int(x1 * 1344), int(y1 * 768), int(x2 * 1344), int(y2 * 768))
    x1, y1, x2, y2 = box
    if meta["phase"] == "submission":
        mask = np.load(WORK / "quality_data" / scene / f"k{meta['k']}_candidate_masks.npz")[meta["selection"]].reshape(shape)
    elif meta["phase"] == "replay":
        mask = torch.load(folder / "replay_state.pt", map_location="cpu", weights_only=False)["frozen"].numpy().reshape(shape)
    else:
        mask = np.zeros(shape, bool)
    spans = np.resize([1, 4, 4, 4, 4], shape[0])
    bounds = np.cumsum(spans)
    video = cv2.VideoCapture(str(folder / "video.mp4"))
    reference = cv2.VideoCapture(str(WORK / "jobs" / scene / "dense/video.mp4"))
    count = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    assert count == geometry["num_frames"]
    indexes = np.minimum(((np.arange(16) + 0.5) * count / 16).astype(int), count - 1)
    per = {
        key: []
        for key in [
            "pixel_L1_full",
            "pixel_L2_full",
            "pixel_L1_local",
            "pixel_L2_local",
            "laplacian_full",
            "laplacian_local",
            "laplacian_error_full",
            "laplacian_error_local",
            "musiq_full",
            "musiq_local",
            "selected_pixel_L1",
            "selected_pixel_L2",
        ]
    }
    token_l1 = np.zeros(shape, float)
    token_l2 = np.zeros(shape, float)
    token_counts = np.zeros(shape[0], int)
    selected_sum = np.zeros(2)
    selected_n = 0
    for index in range(count):
        ok, image = video.read()
        rok, ref = reference.read()
        assert ok and rok, (folder, index)
        difference = (image.astype(np.float32) - ref.astype(np.float32)) / 255
        local = image[y1:y2, x1:x2]
        ld = difference[y1:y2, x1:x2]
        per["pixel_L1_full"].append(float(abs(difference).mean()))
        per["pixel_L2_full"].append(float(np.square(difference).mean()))
        per["pixel_L1_local"].append(float(abs(ld).mean()))
        per["pixel_L2_local"].append(float(np.square(ld).mean()))
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
        rg = cv2.cvtColor(ref, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
        lap = cv2.Laplacian(gray, cv2.CV_32F, ksize=1)
        rlap = cv2.Laplacian(rg, cv2.CV_32F, ksize=1)
        for name, array, refarray in [
            ("full", lap, rlap),
            ("local", lap[y1:y2, x1:x2], rlap[y1:y2, x1:x2]),
        ]:
            per["laplacian_" + name].append(float(array.var()))
            per["laplacian_error_" + name].append(float(abs(array - refarray).mean()))
        ti = int(np.searchsorted(bounds, index, side="right"))
        pixmask = np.repeat(np.repeat(mask[ti], 32, axis=0), 32, axis=1)
        if pixmask.any():
            vals = difference[pixmask]
            selected_sum += np.array([abs(vals).sum(dtype=np.float64), np.square(vals).sum(dtype=np.float64)])
            selected_n += vals.size
            per["selected_pixel_L1"].append(float(abs(vals).mean()))
            per["selected_pixel_L2"].append(float(np.square(vals).mean()))
        token_l1[ti] += abs(difference).mean(2).reshape(24, 32, 42, 32).mean((1, 3))
        token_l2[ti] += np.square(difference).mean(2).reshape(24, 32, 42, 32).mean((1, 3))
        token_counts[ti] += 1
        if index in indexes:
            per["musiq_full"].append(iqa(image, True))
            per["musiq_local"].append(iqa(local, False))
    video.release()
    reference.release()
    assert np.all(token_counts == spans)
    row = {key: (float(np.mean(values)) if len(values) else None) for key, values in per.items()}
    if selected_n:
        row.update(
            selected_pixel_L1=float(selected_sum[0] / selected_n),
            selected_pixel_L2=float(selected_sum[1] / selected_n),
        )
    row.update(
        pixel_RMSE_full=float(np.sqrt(row["pixel_L2_full"])),
        pixel_RMSE_local=float(np.sqrt(row["pixel_L2_local"])),
    )
    row.update(
        **meta,
        frames=count,
        region=ROI[scene][0],
        quality_frame_indices=indexes.tolist(),
        roi_pixels=list(box),
        pixel_units="RGB L1 and squared L2 averaged coordinates in0..1; RMSE=sqrt(L2); native normalized-gray Laplacian variance/error; all frames; MUSIQ16frames",
        quality_compute_device=str(next(MODEL.parameters()).device),
        evaluation_inputs="same LightVAE/full-length encoded video; replay uses dense audio, real inference retains each method joint audio",
    )
    np.savez_compressed(
        folder / "quality_arrays.npz",
        **{k: np.array(v) for k, v in per.items()},
        token_pixel_L1=token_l1 / token_counts[:, None, None],
        token_pixel_L2=token_l2 / token_counts[:, None, None],
    )
    write(folder / "quality.json", row)
    return {
        "scene": scene,
        "tag": meta.get("tag", folder.name),
        "musiq": row["musiq_full"],
        "local": row["musiq_local"],
    }


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--watch", action="store_true")
    p.add_argument("--workers", type=int, default=4)
    a = p.parse_args()
    with concurrent.futures.ProcessPoolExecutor(max_workers=a.workers, initializer=initialize) as pool:
        while True:
            ready = []
            for path in sorted((WORK / "jobs").glob("*/*/decode.json")):
                baseline = WORK / "jobs" / path.parent.parent.name / "dense/decode.json"
                if baseline.exists() and not (path.parent / "quality.json").exists():
                    ready.append(path)
            for r in pool.map(measure, ready):
                print("QUALITY_DONE", json.dumps(r), flush=True)
            jobs = list((WORK / "jobs").glob("*/*/job.json"))
            done = list((WORK / "jobs").glob("*/*/quality.json"))
            print("QUALITY_STATUS", len(done), "/", len(jobs), flush=True)
            if not a.watch or len(done) == len(jobs):
                break
            time.sleep(20)
    rows = [json.loads(p.read_text()) for p in sorted((WORK / "jobs").glob("*/*/quality.json"))]
    write(WORK / "quality_all.json", rows)
    csv_rows(WORK / "quality_all.csv", rows)


if __name__ == "__main__":
    main()
