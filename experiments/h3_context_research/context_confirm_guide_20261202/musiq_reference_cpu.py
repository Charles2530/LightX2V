"""Untouched vbench pyiqa model reference for one identical MUSIQ input."""

import sys

import cv2
import torch
from common import ROOT, WORK, write

sys.path.insert(0, str(ROOT / "runtime/h3_eval/overlay"))
from pyiqa.archs.musiq_arch import MUSIQ

torch.set_num_threads(4)
torch.set_grad_enabled(False)
model = MUSIQ(pretrained_model_path="/mnt/afs_1/charles/models/vbench_cache/pyiqa_model/musiq_spaq_ckpt-358bb6af.pth").eval()
cap = cv2.VideoCapture(str(WORK / "jobs/I02_FACE_seed0/dense/video.mp4"))
cap.set(cv2.CAP_PROP_POS_FRAMES, 96)
ok, im = cap.read()
assert ok
cap.release()
x = torch.from_numpy(cv2.cvtColor(im, cv2.COLOR_BGR2RGB).copy()).permute(2, 0, 1)[None].float() / 255
x = torch.nn.functional.interpolate(x, (293, 512), mode="bilinear", align_corners=False)
write(WORK / "musiq_reference_cpu.json", dict(score=float(model(x)), environment="existingvbench torch2.5.1cpu; unmodifiedpyiqa"))
