"""Existing H3 environment; all experimental hooks live outside LightX2V."""

import os
import sys

from common import ROOT, WORK

sys.dont_write_bytecode = True
os.environ["PYTHONDONTWRITEBYTECODE"] = "1"
for key, leaf in [("TORCHINDUCTOR_CACHE_DIR", "inductor"), ("TRITON_CACHE_DIR", "triton"), ("CUDA_CACHE_PATH", "cuda")]:
    os.environ.setdefault(key, str(WORK / "cache" / leaf))
sys.path[:0] = [str(ROOT), str(ROOT / "tools/h3_5090")]
from run_formal import configure_environment

configure_environment()
import torch

from lightx2v import LightX2VPipeline as LightX2VPipeline
from lightx2v.models.schedulers.minimax_h3.scheduler import MiniMaxH3Scheduler as MiniMaxH3Scheduler


def device_model(value, device="cuda"):
    if torch.is_tensor(value):
        return value.to(device)
    if isinstance(value, dict):
        return {k: device_model(v, device) for k, v in value.items()}
    return value
