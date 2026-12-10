"""VBench image metrics on 16 fixed middle-of-bin frames; CPU, local models."""

import importlib
import json
import sys
from functools import partial
from pathlib import Path

import torch

ROOT = Path(__file__).parent.resolve()
CACHE = Path("/mnt/afs_1/charles/models/vbench_cache")
torch.set_num_threads(8)
torch.set_num_interop_threads(2)
from vbench.utils import load_video

videos = []
for case, variants in [
    ("P1", ["HHHH", "LHHH075", "LLHH075", "LLHH050", "HHH"]),
    ("P5", ["HHHH", "LLHH075", "LLHH050"]),
    ("P2", ["HHHH", "LHHH075", "LLHH075", "LLHH050"]),
    ("P1_sp2", ["HHHH", "LLHH075", "LLHH050"]),
]:
    videos.extend(str(ROOT / case / variant / "measured_0.mp4") for variant in variants)
if len(sys.argv) > 1:
    videos = [str(ROOT / name / "measured_0.mp4") for name in sys.argv[1].split(",")]
result_name = sys.argv[2] if len(sys.argv) > 2 else "vbench_subset.json"
modules = {name: importlib.import_module("vbench." + name) for name in ["subject_consistency", "background_consistency", "imaging_quality", "aesthetic_quality"]}
for module in modules.values():
    module.load_video = partial(load_video, num_frames=16)
results = {"sampling": "16 frames, deterministic middle of 16 equal bins", "device": "cpu", "scope": "custom-input subset; not the full VBench benchmark; one seed per method/case", "metrics": {}}


def save(name, values):
    results["metrics"][name] = values
    (ROOT / result_name).write_text(json.dumps(results, indent=2) + "\n")
    print(name, [(Path(x["video_path"]).parent.name, round(x["video_results"], 4)) for x in values], flush=True)


sys.path.insert(0, str(CACHE / "dino_model/facebookresearch_dino_main"))
import vision_transformer

model = vision_transformer.vit_base(patch_size=16, num_classes=0)
model.load_state_dict(torch.load(CACHE / "dino_model/dino_vitbase16_pretrain.pth", map_location="cpu"))
model.eval().requires_grad_(False)
with torch.inference_mode():
    _, values = modules["subject_consistency"].subject_consistency(model, videos, "cpu", False)
save("subject_consistency", values)
del model
import clip

model, preprocess = clip.load(str(CACHE / "clip_model/ViT-B-32.pt"), device="cpu")
with torch.inference_mode():
    _, values = modules["background_consistency"].background_consistency(model, preprocess, videos, "cpu", False)
save("background_consistency", values)
del model
from pyiqa.archs.musiq_arch import MUSIQ

model = MUSIQ(pretrained_model_path=str(CACHE / "pyiqa_model/musiq_spaq_ckpt-358bb6af.pth"))
model.eval().requires_grad_(False)
with torch.inference_mode():
    _, values = modules["imaging_quality"].technical_quality(model, videos, "cpu", imaging_quality_preprocessing_mode="longer")
save("imaging_quality_raw_0_100", values)
del model
model, _ = clip.load(str(CACHE / "clip_model/ViT-L-14.pt"), device="cpu")
aesthetic = modules["aesthetic_quality"].get_aesthetic_model(str(CACHE / "aesthetic_model/emb_reader"))
with torch.inference_mode():
    _, values = modules["aesthetic_quality"].laion_aesthetic(aesthetic, model, videos, "cpu")
save("aesthetic_quality", values)
