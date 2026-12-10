"""Regression coverage for H3 clean-latent lifting, with CPU-only tensors."""

from unittest.mock import patch

import pytest
import torch

from lightx2v.models.networks.minimax_h3.packing import patchify_video_latents, unpatchify_video_tokens
from lightx2v.models.schedulers.minimax_h3.changing_resolution import MiniMaxH3ChangingResolutionScheduler, resize_spatial
from lightx2v.models.schedulers.minimax_h3.scheduler import MiniMaxH3Scheduler


def config(**overrides):
    return {
        "scheduler_type": "euler",
        "cr_upsample_mode": "bilinear",
        "infer_steps": 4,
        "video_flow_shift": 6,
        "audio_flow_shift": 3,
        "in_channels": 2,
        "audio_in_channels": 2,
        "resolution_rate": [0.5],
        "changing_resolution_steps": [2],
        **overrides,
    }


@pytest.fixture(autouse=True)
def cpu_device():
    with patch("lightx2v.models.schedulers.minimax_h3.scheduler.AI_DEVICE", "cpu"):
        yield


def prepare(scheduler, **kwargs):
    scheduler.prepare(seed=9, num_frames=22, height=128, width=192, text_token_tags=torch.ones(3, dtype=torch.long), **kwargs)
    return scheduler


def fake_prediction(scheduler, step):
    scheduler.step_pre(step)
    scheduler.video_noise_pred = torch.full_like(scheduler.video_latents, 0.25)
    scheduler.audio_noise_pred = torch.full_like(scheduler.audio_latents, -0.5)


def test_audio_rng_schedule_and_updates_are_unchanged():
    baseline = prepare(MiniMaxH3Scheduler(config()))
    progressive = prepare(MiniMaxH3ChangingResolutionScheduler(config()))
    assert torch.equal(baseline.audio_latents, progressive.audio_latents)
    assert torch.equal(baseline.audio_sigmas, progressive.audio_sigmas)
    for step in range(4):
        for scheduler in (baseline, progressive):
            fake_prediction(scheduler, step)
            scheduler.step_post()
        assert torch.equal(baseline.audio_latents, progressive.audio_latents)
    assert progressive.video_latents.shape == baseline.video_latents.shape
    assert progressive.lifted


def test_lift_uses_preupdate_clean_plus_fresh_noise_at_next_sigma():
    scheduler = prepare(MiniMaxH3ChangingResolutionScheduler(config(changing_resolution_steps=[1])))
    fake_prediction(scheduler, 0)
    expected_clean = scheduler.video_latents + scheduler.video_sigmas[0] * scheduler.video_noise_pred
    expected_clean = unpatchify_video_tokens(expected_clean, scheduler.num_latent_frames, 4, 6, channels=2)
    expected_clean = resize_spatial(expected_clean, 8, 12)
    generator = torch.Generator().set_state(scheduler.lift_generator.get_state())
    noise = unpatchify_video_tokens(torch.randn(scheduler.full_noise_rows.shape, generator=generator), scheduler.num_latent_frames, 8, 12, channels=2)
    sigma_next = scheduler.video_sigmas[1]
    expected = patchify_video_latents((1 - sigma_next) * expected_clean + sigma_next * noise)
    scheduler.step_post()
    torch.testing.assert_close(scheduler.video_latents, expected, rtol=0, atol=0)
    assert scheduler.video_noise_pred is None
    assert (scheduler.latent_height, scheduler.latent_width) == (8, 12)


@pytest.mark.parametrize("anchors", [("first",), ("first", "last")])
def test_keyframes_downsample_then_restore_original_rows(anchors):
    conditions = [torch.randn(1, 2, 1, 8, 12) for _ in anchors]
    scheduler = prepare(MiniMaxH3ChangingResolutionScheduler(config()), keyframe_anchors=anchors, condition_video_latents=conditions)
    full_rows = scheduler.full_condition_rows.clone()
    low_rows = scheduler.video_latents[: scheduler.num_condition_video_rows].clone()
    assert low_rows.shape[0] == len(anchors) * 6
    for step in range(2):
        fake_prediction(scheduler, step)
        scheduler.step_post()
        if step == 0:
            assert torch.equal(scheduler.video_latents[: scheduler.num_condition_video_rows], low_rows)
    assert torch.equal(scheduler.video_latents[: scheduler.num_condition_video_rows], full_rows)
    assert scheduler.layout.sequence_length == scheduler.layout_cpu.sequence_length
    assert scheduler.layout.video_indices.numel() == scheduler.video_latents.shape[0]


def test_rope_footprint_matches_full_canvas_without_double_scaling():
    scheduler = prepare(MiniMaxH3ChangingResolutionScheduler(config(resolution_rate=[0.75])))
    low = scheduler.layout_cpu
    full = scheduler.full_state["layout_cpu"]
    low_pos = low.position_ids[low.video_indices]
    full_pos = full.position_ids[full.video_indices]
    for axis, count in [(1, scheduler.latent_height // 2), (2, scheduler.latent_width // 2)]:
        grid = low_pos[:, axis].unique(sorted=True)
        target_grid = full_pos[:, axis].unique(sorted=True)
        torch.testing.assert_close(grid[0], target_grid[0])
        torch.testing.assert_close((grid[1] - grid[0]) * count, (target_grid[1] - target_grid[0]) * len(target_grid))
    assert torch.equal(low.position_ids[low.audio_indices], full.position_ids[full.audio_indices])
    assert torch.equal(low.position_ids[low.text_indices], full.position_ids[full.text_indices])


def test_prepare_resets_lift_and_is_deterministic():
    scheduler = prepare(MiniMaxH3ChangingResolutionScheduler(config()))
    low = scheduler.video_latents.clone()
    for step in range(4):
        fake_prediction(scheduler, step)
        scheduler.step_post()
    scheduler.clear()
    assert scheduler.full_state is None
    prepare(scheduler)
    assert not scheduler.lifted
    assert torch.equal(low, scheduler.video_latents)


def test_spatial_resize_never_mixes_time():
    latent = torch.zeros(1, 1, 2, 4, 6)
    latent[:, :, 1] = 7
    resized = resize_spatial(latent, 8, 12)
    assert resized.shape == (1, 1, 2, 8, 12)
    assert torch.equal(resized[:, :, 0], torch.zeros(1, 1, 8, 12))
    assert torch.equal(resized[:, :, 1], torch.full((1, 1, 8, 12), 7.0))


@pytest.mark.parametrize(
    "overrides",
    [
        {"resolution_rate": [0]},
        {"resolution_rate": [1]},
        {"resolution_rate": [float("nan")]},
        {"changing_resolution_steps": [0]},
        {"changing_resolution_steps": [4]},
        {"changing_resolution_steps": [True]},
        {"resolution_rate": [0.5, 0.75]},
        {"feature_caching": "DPCache"},
        {"attn_type": "veda_attn"},
    ],
)
def test_invalid_config_rejected(overrides):
    with pytest.raises(ValueError):
        MiniMaxH3ChangingResolutionScheduler(config(**overrides))


@pytest.mark.parametrize("kwargs", [{"draft_steps": 1}, {"references": []}, {"source_video_latents": torch.zeros(1)}])
def test_unsupported_request_rejected(kwargs):
    with pytest.raises(ValueError):
        prepare(MiniMaxH3ChangingResolutionScheduler(config()), **kwargs)


@pytest.mark.parametrize("rate", [0.5, 0.75])
def test_patch_roundtrip_and_unit_noise(rate):
    scheduler = prepare(MiniMaxH3ChangingResolutionScheduler(config(resolution_rate=[rate])))
    rows = scheduler.video_latents
    latent = unpatchify_video_tokens(rows, scheduler.num_latent_frames, scheduler.latent_height, scheduler.latent_width, channels=2)
    assert torch.equal(rows, patchify_video_latents(latent))
    assert abs(float(latent.mean())) < 1e-6
    assert abs(float(latent.std()) - 1) < 1e-6


def test_sigma_bump_restores_on_clear_and_prepare():
    scheduler = prepare(MiniMaxH3ChangingResolutionScheduler(config(cr_sigma_bump=0.03)))
    original = scheduler.video_sigmas.clone()
    for step in range(2):
        fake_prediction(scheduler, step)
        scheduler.step_post()
    torch.testing.assert_close(scheduler.video_sigmas[2], original[2] + 0.03)
    assert torch.equal(scheduler.video_timesteps[2], 1 - scheduler.video_sigmas[2])
    scheduler.clear()
    assert torch.equal(scheduler.video_sigmas, original)
    prepare(scheduler)
    assert torch.equal(scheduler.video_sigmas, original)


@pytest.mark.parametrize(
    "options",
    [
        {"cr_upsample_mode": "invalid"},
        {"cr_lowres_noise": "invalid"},
        {"cr_renoise_noise": "invalid"},
        {"cr_condition_downsample": "reencode"},
        {"cr_sigma_bump": -0.1},
        {"cr_sigma_bump": float("nan")},
        {"cr_sigma_bump": 0.03, "use_adaln_cache": True},
        {"scheduler_type": "reference_blend"},
    ],
)
def test_unsupported_ablations_rejected(options):
    with pytest.raises(ValueError):
        MiniMaxH3ChangingResolutionScheduler(config(**options))


def test_half_noise_is_average_of_nonoverlapping_pixels():
    scheduler = prepare(MiniMaxH3ChangingResolutionScheduler(config()))
    full = unpatchify_video_tokens(scheduler.full_noise_rows, scheduler.num_latent_frames, 8, 12, channels=2)
    expected = resize_spatial(full, 4, 6, "area")
    expected = (expected - expected.mean()) / expected.std()
    assert torch.equal(scheduler.video_latents, patchify_video_latents(expected))


def test_fresh_lift_noise_is_independent_of_initial_noise():
    scheduler = prepare(MiniMaxH3ChangingResolutionScheduler(config()))
    generator = torch.Generator().set_state(scheduler.lift_generator.get_state())
    fresh = torch.randn(scheduler.full_noise_rows.shape, generator=generator)
    correlation = torch.corrcoef(torch.stack((fresh.flatten(), scheduler.full_noise_rows.flatten())))[0, 1]
    assert abs(float(correlation)) < 0.1


"""/mnt/afs_1/charles/codes/5090/LightX2V-main/.venv_h3_runtime/bin/python -m pytest /mnt/afs_1/charles/codes/5090/LightX2V-main/tests/test_minimax_h3_progressive_resolution.py -q"""
