"""CPU quality/audio metrics with fixed time sampling and explicit missing data."""

import argparse
import json
import math
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
WORK = ROOT / "experiments/h3_progressive"
sys.path.insert(0, str(ROOT / "runtime/h3_eval/overlay"))
os.environ["TORCH_HOME"] = str(ROOT / "runtime/h3_eval/torch_cache")
import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.signal import resample_poly


def sample_video(path, fps=4, count=None):
    cap = cv2.VideoCapture(str(path))
    length = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    source_fps = cap.get(cv2.CAP_PROP_FPS)
    if length < 2 or source_fps <= 0:
        raise ValueError(f"Invalid video: {path}")
    indexes = (
        np.minimum(np.arange(length / source_fps * fps).astype(float) * source_fps / fps, length - 1).astype(int)
        if count is None
        else np.minimum(((np.arange(count) + 0.5) * length / count).astype(int), length - 1)
    )
    frames = []
    for index in indexes:
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(index))
        ok, image = cap.read()
        if not ok:
            raise ValueError((path, int(index)))
        frames.append(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    cap.release()
    return np.stack(frames), indexes.tolist()


def tensor(frames):
    return torch.from_numpy(frames).permute(0, 3, 1, 2).float()


def audio_metrics(path):
    import pyloudnorm as pyln

    data = subprocess.check_output(["ffmpeg", "-v", "error", "-i", str(path), "-map", "0:a:0", "-ar", "32000", "-ac", "2", "-f", "f32le", "-"])
    audio = np.frombuffer(data, dtype=np.float32).reshape(-1, 2).astype(np.float64)
    lufs = float(pyln.Meter(32000).integrated_loudness(audio))
    peak = float(np.max(np.abs(resample_poly(audio, 4, 1, axis=0))))
    return {
        "integrated_lufs": lufs if np.isfinite(lufs) else None,
        "silence_nonfinite_lufs": not np.isfinite(lufs),
        "true_peak_4x_dbtp": float(20 * np.log10(max(peak, 1e-12))),
        "audio_duration_s": len(audio) / 32000,
    }


def endpoint_metrics(video, input_path, which, lpips):
    cap = cv2.VideoCapture(str(video))
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.set(cv2.CAP_PROP_POS_FRAMES, 0 if which == "first" else count - 1)
    ok, image = cap.read()
    cap.release()
    if not ok:
        raise ValueError(video)
    target = cv2.imread(str(input_path))
    target = cv2.resize(target, (image.shape[1], image.shape[0]), interpolation=cv2.INTER_LANCZOS4)
    mse = float(np.mean((image.astype(np.float64) - target) ** 2))
    frames = np.stack([cv2.cvtColor(x, cv2.COLOR_BGR2RGB) for x in [image, target]])
    x = F.interpolate(tensor(frames), size=(256, 448), mode="bilinear", align_corners=False) / 127.5 - 1
    with torch.inference_mode():
        distance = float(lpips(x[:1], x[1:]).mean())
    return {which + "_psnr_db": 10 * math.log10(255**2 / max(mse, 1e-12)), which + "_lpips_256x448": distance}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--baseline", default=str(WORK / "stage1/baseline"))
    parser.add_argument("--output", default=str(WORK / "stage1/metrics"))
    parser.add_argument("--candidate", help="Optional matching prompt/seed tree to compare against HHHH")
    args = parser.parse_args()
    baseline = Path(args.baseline)
    candidate = Path(args.candidate) if args.candidate else baseline
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    torch.set_num_threads(8)
    torch.set_num_interop_threads(2)
    import clip
    import lpips
    from pyiqa.archs.musiq_arch import MUSIQ
    from vbench.utils import clip_transform, dino_transform

    cache = Path("/mnt/afs_1/charles/models/vbench_cache")
    sys.path.insert(0, str(cache / "dino_model/facebookresearch_dino_main"))
    import vision_transformer

    dino = vision_transformer.vit_base(patch_size=16, num_classes=0)
    dino.load_state_dict(torch.load(cache / "dino_model/dino_vitbase16_pretrain.pth", map_location="cpu", weights_only=True))
    dino.eval().requires_grad_(False)
    clip_b, _ = clip.load(str(cache / "clip_model/ViT-B-32.pt"), device="cpu")
    clip_l, _ = clip.load(str(cache / "clip_model/ViT-L-14.pt"), device="cpu")
    musiq = MUSIQ(pretrained_model_path=str(cache / "pyiqa_model/musiq_spaq_ckpt-358bb6af.pth")).eval().requires_grad_(False)
    aesthetic = torch.nn.Linear(768, 1)
    aesthetic.load_state_dict(torch.load(cache / "aesthetic_model/emb_reader/sa_0_4_vit_l_14_linear.pth", map_location="cpu", weights_only=True))
    aesthetic.eval()
    lp = lpips.LPIPS(net="squeeze").eval().requires_grad_(False)
    manifest = json.loads((WORK / "eval_set.json").read_text())
    available = [json.loads(p.read_text()) for p in candidate.glob("*/seed_*/metrics.json")]
    actual_prompt_count = len({r["id"] for r in available})
    actual_seed_count = len({r["seed"] for r in available})

    def consistency(features):
        features = F.normalize(features, dim=-1)
        return float(((features[1:] * features[:-1]).sum(-1).clamp_min(0) + (features[1:] * features[:1]).sum(-1).clamp_min(0)).mean() / 2)

    with torch.inference_mode():
        for item in manifest["prompts"]:
            for seed in manifest["seeds"]:
                reference = baseline / item["id"] / f"seed_{seed}"
                src = candidate / item["id"] / f"seed_{seed}"
                dst = output / item["id"] / f"seed_{seed}.json"
                dst.parent.mkdir(exist_ok=True)
                if dst.exists():
                    continue
                if not (src / "metrics.json").exists() or not (reference / "metrics.json").exists():
                    continue
                video = src / "video.mp4"
                deviation = 0.0
                if args.candidate:
                    cand_frames, _ = sample_video(video, fps=4)
                    ref_frames, _ = sample_video(reference / "video.mp4", fps=4)
                    if cand_frames.shape != ref_frames.shape:
                        raise ValueError("LPIPS paired videos must have matching duration/geometry")
                    values = []
                    for c, r in zip(tensor(cand_frames).split(4), tensor(ref_frames).split(4)):
                        c = F.interpolate(c, size=(256, 448), mode="bilinear", align_corners=False) / 127.5 - 1
                        r = F.interpolate(r, size=(256, 448), mode="bilinear", align_corners=False) / 127.5 - 1
                        values.extend(lp(c, r).flatten().tolist())
                    deviation = float(np.mean(values))
                frames, indexes = sample_video(video, fps=4)
                small, sixteen = sample_video(video, count=16)
                dt = dino_transform(224)(tensor(frames))
                ct = clip_transform(224)(tensor(frames))
                dfeatures = torch.cat([dino(x) for x in dt.split(8)])
                cfeatures = torch.cat([clip_b.encode_image(x) for x in ct.split(8)])
                # The requested high-pass temporal statistic, kept separate
                # from RAFT flow compensation which is evaluated separately.
                gray = np.stack([cv2.cvtColor(x, cv2.COLOR_RGB2GRAY).astype(np.float32) / 255 for x in frames])
                hp = gray - np.stack([cv2.GaussianBlur(x, (0, 0), 1.0) for x in gray])
                image_scores = []
                aesthetic_scores = []
                for frame in tensor(small):
                    image = F.interpolate(frame[None], size=(293, 512), mode="bilinear", align_corners=False) / 255
                    image_scores.append(float(musiq(image)))
                embeds = F.normalize(clip_l.encode_image(clip_transform(224)(tensor(small))).float(), dim=-1)
                aesthetic_score = float(aesthetic(embeds).mean() / 10)
                result = {
                    "id": item["id"],
                    "seed": seed,
                    "variant": "candidate" if args.candidate else "HHHH",
                    "categories": item["categories"],
                    "task": item["task"],
                    "n_prompts": actual_prompt_count,
                    "n_seeds": actual_seed_count,
                    "device": "CPU metrics; generation single RTX 5090",
                    "consistency_sampling_fps": 4,
                    "consistency_frame_indices": indexes,
                    "quality_frame_indices": sixteen,
                    "subject_consistency": consistency(dfeatures),
                    "background_consistency": consistency(cfeatures),
                    "musiq": float(np.mean(image_scores)),
                    "aesthetic": aesthetic_score,
                    "highpass_temporal_mad": float(np.mean(np.abs(hp[1:] - hp[:-1]))),
                    "lpips_deviation_from_same_seed_hhhh": deviation,
                    "lpips_deviation_note": "paired departure, not a quality score" if args.candidate else "self-reference baseline, not a quality score or repeat measurement",
                    **audio_metrics(video),
                    "clap_similarity": None,
                    "desync": None,
                    "face_identity_cosine": None,
                    "missing": {
                        "clap_similarity": "No local CLAP checkpoint found",
                        "desync": "No local Synchformer checkpoint found",
                        "face_identity_cosine": "No local face recognition checkpoint found",
                    },
                    "generation_resource": json.loads((src / "metrics.json").read_text())["resource"],
                }
                for which in ["first", "last"]:
                    ref = reference / f"input_{which}.png"
                    if ref.exists():
                        result.update(endpoint_metrics(video, ref, which, lp))
                dst.write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
                print("METRICS", item["id"], seed, result["musiq"], result["integrated_lufs"], flush=True)


if __name__ == "__main__":
    main()
