"""Existing CPU DINO/CLIP/aesthetic/LUFS recipe, without new downloads."""

import hashlib
import importlib.util
import json
import sys

import numpy as np
import torch
from common import ROOT, WORK, csv_rows, write

sys.path.insert(0, str(ROOT / "runtime/h3_eval/overlay"))
spec = importlib.util.spec_from_file_location("old_metrics", ROOT / "experiments/h3_progressive/eval/metrics.py")
m = importlib.util.module_from_spec(spec)
spec.loader.exec_module(m)
import clip
import cv2
from vbench.utils import clip_transform, dino_transform


def main():
    torch.set_num_threads(8)
    torch.set_num_interop_threads(1)
    torch.set_grad_enabled(False)
    cv2.setNumThreads(1)
    cache = ROOT.parent.parent.parent / "models/vbench_cache"
    cache = __import__("pathlib").Path("/mnt/afs_1/charles/models/vbench_cache")
    sys.path.insert(0, str(cache / "dino_model/facebookresearch_dino_main"))
    import vision_transformer

    dino = vision_transformer.vit_base(patch_size=16, num_classes=0)
    dino.load_state_dict(torch.load(cache / "dino_model/dino_vitbase16_pretrain.pth", weights_only=True, map_location="cpu"))
    dino.eval()
    cb, _ = clip.load(str(cache / "clip_model/ViT-B-32.pt"), device="cpu")
    cl, _ = clip.load(str(cache / "clip_model/ViT-L-14.pt"), device="cpu")
    aesthetic = torch.nn.Linear(768, 1)
    aesthetic.load_state_dict(torch.load(cache / "aesthetic_model/emb_reader/sa_0_4_vit_l_14_linear.pth", weights_only=True, map_location="cpu"))
    aesthetic.eval()

    from easydict import EasyDict
    from vbench.third_party.RAFT.core.raft import RAFT

    raft = RAFT(EasyDict(small=True, mixed_precision=False, alternate_corr=False, dropout=0))
    state = torch.load(cache / "raft_model/models/raft-small.pth", map_location="cpu", weights_only=True)
    raft.load_state_dict({key.removeprefix("module."): value for key, value in state.items()})
    raft.eval().requires_grad_(False)

    def anti(video, frames):
        cap = cv2.VideoCapture(str(video))
        ratios = []
        lap = []
        window = None
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY).astype(np.float32) / 255
            lap.append(float(np.log1p(cv2.Laplacian(gray, cv2.CV_32F, ksize=1).var())))
            if window is None:
                h, w = gray.shape
                window = np.outer(np.hanning(h), np.hanning(w)).astype(np.float32)
                fy = np.fft.fftfreq(h)[:, None]
                fx = np.fft.fftfreq(w)[None, :]
                mask = fy * fy + fx * fx > 0.125**2
            spectrum = cv2.dft((gray - gray.mean()) * window, flags=cv2.DFT_COMPLEX_OUTPUT)
            energy = (spectrum**2).sum(-1)
            energy[0, 0] = 0
            ratios.append(float(energy[mask].sum() / max(float(energy.sum()), 1e-20)))
        cap.release()
        images = torch.from_numpy(np.stack([cv2.resize(x, (392, 224), interpolation=cv2.INTER_AREA) for x in frames])).permute(0, 3, 1, 2).float()
        magnitudes = []
        for first, last in zip(images[:-1], images[1:]):
            _, flow = raft(first[None], last[None], iters=12, test_mode=True)
            magnitudes.append(float(flow.square().sum(1).sqrt().mean()))
        return {
            "fft_high_energy_ratio": float(np.mean(ratios)),
            "fft_high_frequency_ratio": float(np.mean(ratios)),
            "laplacian_log_mean": float(np.mean(lap)),
            "fft_threshold_cycles_pixel": 0.125,
            "fft_window": "Hann",
            "fft_excludes_dc": True,
            "raft_mean_flow_pixels": float(np.mean(magnitudes)),
            "motion_sampling_fps": 4,
            "motion_resolution": [224, 392],
            "flow_iters": 12,
        }

    def consistency(f):
        f = torch.nn.functional.normalize(f, dim=-1)
        return float((((f[1:] * f[:-1]).sum(-1).clamp_min(0) + (f[1:] * f[:1]).sum(-1).clamp_min(0)) / 2).mean())

    rows = []
    seen = {}
    for p in sorted((WORK / "jobs").glob("*/*/job.json")):
        meta = json.loads(p.read_text())
        if meta["phase"] != "online":
            continue
        dst = p.parent / "extended_quality.json"
        video = p.parent / "video.mp4"
        digest = hashlib.sha256(video.read_bytes()).hexdigest()
        if dst.exists():
            r = json.loads(dst.read_text())
        elif digest in seen:
            r = {**seen[digest], **meta, "tag": p.parent.name, "identical_media_sha256": digest}
            write(dst, r)
        else:
            frames, indexes = m.sample_video(video, fps=4)
            sixteen, ids = m.sample_video(video, count=16)
            dt = dino_transform(224)(m.tensor(frames))
            ct = clip_transform(224)(m.tensor(frames))
            df = torch.cat([dino(x) for x in dt.split(8)])
            cf = torch.cat([cb.encode_image(x) for x in ct.split(8)])
            embeds = torch.nn.functional.normalize(cl.encode_image(clip_transform(224)(m.tensor(sixteen))).float(), dim=-1)
            gray = np.stack([cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255 for x in frames])
            hp = gray - np.stack([cv2.GaussianBlur(x, (0, 0), 1) for x in gray])
            r = {
                **meta,
                "subject_consistency": consistency(df),
                "background_consistency": consistency(cf),
                "aesthetic": float(aesthetic(embeds).mean() / 10),
                "highpass_temporal_mad": float(abs(hp[1:] - hp[:-1]).mean()),
                **anti(video, frames),
                "motion_definition": "RAFT-small mean flow, 224x392, 4fps, 12iters, same existing evaluation; highpass MAD reported separately",
                "sample_indices": indexes,
                **m.audio_metrics(video),
            }
            write(dst, r)
            print("EXTENDED_DONE", meta["scene"], meta["method"], flush=True)
        seen[digest] = r
        rows.append(r)
    csv_rows(WORK / "extended_quality.csv", rows)
    write(WORK / "extended_quality.json", rows)


if __name__ == "__main__":
    main()
