"""CPU-only decode LPIPS and paired original-definition image metrics."""

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
WORK = ROOT / "experiments/h3_progressive"
OUT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / "runtime/h3_eval/overlay"), str(WORK / "eval")]
os.environ["TORCH_HOME"] = str(ROOT / "runtime/h3_eval/torch_cache")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--threads", type=int, default=4)
    args = parser.parse_args()
    import clip
    import cv2
    import lpips
    import numpy as np
    import torch
    import torch.nn.functional as F
    from metrics import sample_video, tensor
    from pyiqa.archs.musiq_arch import MUSIQ
    from vbench.utils import clip_transform, dino_transform

    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    cv2.setNumThreads(1)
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
    aesthetic.eval().requires_grad_(False)
    lp = lpips.LPIPS(net="squeeze").eval().requires_grad_(False)

    def consistency(features):
        features = F.normalize(features, dim=-1)
        return float(((features[1:] * features[:-1]).sum(-1).clamp_min(0) + (features[1:] * features[:1]).sum(-1).clamp_min(0)).mean() / 2)

    tasks = sorted((OUT / "replay").glob("*/*/seed_*/pair.json"))
    with torch.inference_mode():
        for path in tasks[args.shard :: args.shards]:
            dst = path.parent / "quality.json"
            if dst.exists():
                continue
            pair = json.loads(path.read_text())
            samples = [torch.load(path.parent / f"{precision}_sample_rgb.pt", weights_only=True, map_location="cpu") for precision in ["fp16", "fp8"]]
            inputs = [F.interpolate(sample.permute(0, 3, 1, 2).float(), size=(256, 448), mode="bilinear", align_corners=False) / 127.5 - 1 for sample in samples]
            distance = float(lp(inputs[0], inputs[1]).mean())
            values = {}
            for precision in ["fp16", "fp8"]:
                video = path.parent / f"{precision}.mp4"
                frames, indexes = sample_video(video, fps=4)
                small, sixteen = sample_video(video, count=16)
                dt = dino_transform(224)(tensor(frames))
                ct = clip_transform(224)(tensor(frames))
                dfeatures = torch.cat([dino(x) for x in dt.split(8)])
                cfeatures = torch.cat([clip_b.encode_image(x) for x in ct.split(8)])
                scores = [float(musiq(F.interpolate(frame[None], size=(293, 512), mode="bilinear", align_corners=False) / 255)) for frame in tensor(small)]
                embeds = F.normalize(clip_l.encode_image(clip_transform(224)(tensor(small))).float(), dim=-1)
                values[precision] = {
                    "id": pair["id"],
                    "seed": pair["seed"],
                    "source": pair["source"],
                    "categories": pair["categories"],
                    "task": pair["task"],
                    "precision": precision,
                    "subject_consistency": consistency(dfeatures),
                    "background_consistency": consistency(cfeatures),
                    "musiq": float(np.mean(scores)),
                    "aesthetic": float(aesthetic(embeds).mean() / 10),
                    "laplacian_log_mean": pair["rows"][precision]["laplacian_log_mean"],
                    "consistency_sampling_fps": 4,
                    "consistency_frame_indices": indexes,
                    "quality_frame_indices": sixteen,
                    "device": "CPU",
                }
            result = {
                "id": pair["id"],
                "seed": pair["seed"],
                "source": pair["source"],
                "categories": pair["categories"],
                "task": pair["task"],
                "lpips_decoded_256x448_16frames": distance,
                "psnr_uint8": pair["psnr_uint8"],
                "laplacian_delta": pair["laplacian_delta"],
                "metrics": values,
            }
            dst.write_text(json.dumps(result, indent=2) + "\n")
            print("VAE_QUALITY", pair["source"], pair["id"], pair["seed"], distance, flush=True)


if __name__ == "__main__":
    main()
