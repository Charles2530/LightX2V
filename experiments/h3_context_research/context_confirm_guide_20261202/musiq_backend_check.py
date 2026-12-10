"""Compare identical MUSIQ inputs on CPU/CUDA before post-timing GPU quality evaluation."""

import json
import sys

import cv2
import torch
from common import ROOT, WORK, write

sys.path.insert(0, str(ROOT / "runtime/h3_eval/overlay"))
from musiq_loader import load_class

MUSIQ = load_class()


def main():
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
    cpu = float(model(x))
    model = model.cuda()
    gpu = float(model(x.cuda()))
    difference = abs(cpu - gpu)
    assert difference < 0.002, (cpu, gpu)
    reference = json.loads((WORK / "musiq_reference_cpu.json").read_text())["score"]
    assert abs(reference - gpu) < 0.002, (reference, gpu)
    write(
        WORK / "musiq_backend_check.json",
        dict(cpu=cpu, cuda=gpu, original_cpu=reference, absolute_difference=difference, original_vs_cuda=abs(reference - gpu), input="same I02 frame96 at293x512", tolerance=0.002),
    )
    print("MUSIQ_BACKEND_VERIFIED", difference, flush=True)


if __name__ == "__main__":
    main()
"""CUDA_VISIBLE_DEVICES=1 /mnt/afs_1/charles/envs/vbench/bin/python /mnt/afs_1/charles/experiments/context_confirm_guide_20261202/musiq_backend_check.py"""
