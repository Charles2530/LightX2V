"""CPU contracts for task-local endpoint and suffix controls."""

import importlib.util
from pathlib import Path
from unittest.mock import patch

import torch

ROOT = Path(__file__).parents[1]
spec = importlib.util.spec_from_file_location("control_scheduler", ROOT / "experiments/h3_progressive/stage4/control_scheduler.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)


def config(**kw):
    return {
        "infer_steps": 4,
        "scheduler_type": "euler",
        "in_channels": 2,
        "audio_in_channels": 2,
        "video_flow_shift": 6,
        "audio_flow_shift": 3,
        "resolution_rate": [0.5],
        "changing_resolution_steps": [2],
        **kw,
    }


def test_suffix_skips_low_forwards_and_uses_declared_schedule():
    with patch("lightx2v.models.schedulers.minimax_h3.scheduler.AI_DEVICE", "cpu"):
        s = module.SuffixControlScheduler(config())
        s.prepare(0, 22, 128, 192, torch.ones(3, dtype=torch.long))
    assert s.start_step_index == 2 and s.infer_steps == 4
    assert s.layout.video_indices.numel() == s.video_latents.shape[0]
    torch.testing.assert_close(s.video_sigmas[2:], torch.tensor([0.9463684558868408, 0.7360643744468689, 0]))


def test_high_renoise_jump_is_explicit_not_clipped():
    with patch("lightx2v.models.schedulers.minimax_h3.scheduler.AI_DEVICE", "cpu"):
        s = module.SignalControlScheduler(config(cr_lift_sigma=0.99))
        s.prepare(0, 22, 128, 192, torch.ones(3, dtype=torch.long))
        for i in range(2):
            s.step_pre(i)
            s.video_noise_pred = torch.full_like(s.video_latents, 0.1)
            s.audio_noise_pred = torch.zeros_like(s.audio_latents)
            s.step_post()
    assert abs(float(s.video_sigmas[2]) - 0.99) < 1e-6
    assert float(s.video_sigmas[2]) > float(s.video_sigmas[1])
    assert s.lifted and s.video_latents.shape[0] == s.layout.video_indices.numel()


def test_spatial_gaussian_preserves_constant_and_never_mixes_time():
    x = torch.ones(1, 2, 3, 8, 12)
    x[:, :, 1] *= 3
    y = module.gaussian_spatial(x, 4)
    torch.testing.assert_close(x, y)


"""/mnt/afs_1/charles/codes/5090/LightX2V-main/.venv_h3_runtime/bin/python -m pytest /mnt/afs_1/charles/codes/5090/LightX2V-main/tests/test_h3_signal_controls.py -q"""
