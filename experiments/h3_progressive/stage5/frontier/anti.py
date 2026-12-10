"""Per-frame native sharpness and actual RAFT flow magnitude, CPU-only."""

import argparse
import concurrent.futures
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
WORK = ROOT / "experiments/h3_progressive"
S = Path(__file__).resolve().parent
sys.path.insert(0, str(WORK / "eval"))


def init_worker():
    import cv2
    import torch
    from easydict import EasyDict
    from vbench.third_party.RAFT.core.raft import RAFT

    global MODEL
    cv2.setNumThreads(1)
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    MODEL = RAFT(EasyDict(small=True, mixed_precision=False, alternate_corr=False, dropout=0))
    path = "/mnt/afs_1/charles/models/vbench_cache/raft_model/models/raft-small.pth"
    state = torch.load(path, map_location="cpu", weights_only=True)
    MODEL.load_state_dict({k.removeprefix("module."): v for k, v in state.items()})
    MODEL.eval().requires_grad_(False)


def measure(task):
    import cv2
    import numpy as np
    import torch
    from metrics import sample_video

    variant, pid, seed, video, timing_path, output = task
    dst = output / variant / pid / f"seed_{seed}.json"
    dst.parent.mkdir(parents=True, exist_ok=True)
    if dst.exists():
        return str(dst)
    capture = cv2.VideoCapture(str(video))
    fps = capture.get(cv2.CAP_PROP_FPS)
    count = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
    logvar = []
    ratios = []
    window = None
    mask = None
    while True:
        ok, frame = capture.read()
        if not ok:
            break
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
        logvar.append(float(np.log1p(cv2.Laplacian(gray, cv2.CV_32F, ksize=1).var())))
        if window is None:
            h, w = gray.shape
            window = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
            fy = np.fft.fftfreq(h)[:, None]
            fx = np.fft.fftfreq(w)[None, :]
            mask = (fy * fy + fx * fx) > 0.125**2
        centered = (gray - gray.mean()) * window
        spectrum = cv2.dft(centered, flags=cv2.DFT_COMPLEX_OUTPUT)
        energy = (spectrum**2).sum(-1)
        energy[0, 0] = 0
        ratios.append(float(energy[mask].sum() / max(float(energy.sum()), 1e-20)))
    capture.release()
    if len(logvar) != count:
        raise ValueError((video, len(logvar), count))
    frames, indexes = sample_video(video, fps=4)
    images = torch.from_numpy(np.stack([cv2.resize(x, (392, 224), interpolation=cv2.INTER_AREA) for x in frames])).permute(0, 3, 1, 2).float()
    magnitudes = []
    with torch.inference_mode():
        for a, b in zip(images[:-1], images[1:]):
            _, flow = MODEL(a[None], b[None], iters=12, test_mode=True)
            magnitudes.append(float(flow.square().sum(1).sqrt().mean()))
    timing = json.loads(timing_path.read_text())
    row = {
        "variant": variant,
        "id": pid,
        "seed": seed,
        "frame_count": count,
        "fps": fps,
        "laplacian_log_mean": float(np.mean(logvar)),
        "fft_high_energy_ratio": float(np.mean(ratios)),
        "fft_threshold_cycles_pixel": 0.125,
        "fft_excludes_dc": True,
        "fft_window": "Hann",
        "sharpness_native_hw": list(gray.shape),
        "raft_mean_flow_pixels": float(np.mean(magnitudes)),
        "motion_sampling_fps": 4,
        "motion_resolution": [224, 392],
        "flow_iters": 12,
        "motion_frame_indices": indexes,
        "generation_resource": timing["resource"],
        "notes": "Sharpness and motion proxies, not semantic quality or AV synchronization. Motion in pixels per 0.25 second at resized geometry.",
    }
    temp = dst.with_suffix(".tmp")
    temp.write_text(json.dumps(row, indent=2) + "\n")
    temp.replace(dst)
    return str(dst)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    tasks = []
    for path in sorted(args.source.glob("*/*/seed_*/video.mp4")):
        variant = path.parents[2].name
        tasks.append((variant, path.parent.parent.name, int(path.parent.name[5:]), path, path.parent / "metrics.json", args.output))
    with concurrent.futures.ProcessPoolExecutor(max_workers=args.workers, initializer=init_worker) as pool:
        for i, result in enumerate(pool.map(measure, tasks), 1):
            print("ANTI", i, result, flush=True)
    (args.output / "done.json").write_text(json.dumps({"n_samples": len(tasks), "device": "CPU", "workers": args.workers}) + "\n")


if __name__ == "__main__":
    main()
