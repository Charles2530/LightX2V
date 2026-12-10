"""CPU tests for stage-3 mixed grids and audio diagnostic alignment."""

from unittest.mock import patch

import pytest
import torch

from lightx2v.models.schedulers.minimax_h3.changing_resolution import MiniMaxH3ChangingResolutionScheduler
from lightx2v.models.schedulers.minimax_h3.staged_resolution import MiniMaxH3StagedResolutionScheduler


def config(**options):
    return {
        "infer_steps": 4,
        "scheduler_type": "euler",
        "in_channels": 2,
        "audio_in_channels": 2,
        "video_flow_shift": 6.0,
        "audio_flow_shift": 3.0,
        "resolution_rate": [0.5],
        "changing_resolution_steps": [2],
        **options,
    }


def prepare(scheduler, **kwargs):
    scheduler.prepare(9, 22, 128, 192, torch.ones(3, dtype=torch.long), **kwargs)
    return scheduler


@pytest.fixture(autouse=True)
def cpu_device():
    with patch("lightx2v.models.schedulers.minimax_h3.scheduler.AI_DEVICE", "cpu"):
        yield


def advance(s, step):
    s.step_pre(step)
    s.video_noise_pred = torch.full_like(s.video_latents, 0.2)
    s.audio_noise_pred = torch.full_like(s.audio_latents, -0.1)
    s.step_post()


def test_no_ablation_matches_existing_single_lift_bitwise():
    a = prepare(MiniMaxH3ChangingResolutionScheduler(config()))
    b = prepare(MiniMaxH3StagedResolutionScheduler(config()))
    assert torch.equal(a.video_latents, b.video_latents)
    for step in range(4):
        advance(a, step)
        advance(b, step)
        assert torch.equal(a.video_latents, b.video_latents)
        assert torch.equal(a.audio_latents, b.audio_latents)


def test_mixed_grid_uses_two_clean_transitions_and_preserves_geometry():
    s = prepare(MiniMaxH3StagedResolutionScheduler(config(resolution_rate=[0.375], cr_intermediate_rate=0.5)))
    full = s.full_state["layout_cpu"].sequence_length
    assert (s.latent_height, s.latent_width) == (4, 4)
    advance(s, 0)
    assert (s.latent_height, s.latent_width) == (4, 6)
    assert s.video_latents.shape[0] == len(s.layout.video_indices)
    advance(s, 1)
    assert (s.latent_height, s.latent_width) == (8, 12)
    assert s.layout.sequence_length == full
    advance(s, 2)
    advance(s, 3)
    assert torch.isfinite(s.video_latents).all()


def test_full_keyframe_conditions_are_preserved_at_low_grid():
    s = prepare(
        MiniMaxH3StagedResolutionScheduler(config(cr_keep_full_condition=True)), keyframe_anchors=("first", "last"), condition_video_latents=[torch.randn(1, 2, 1, 8, 12), torch.randn(1, 2, 1, 8, 12)]
    )
    assert s.num_condition_video_rows == 48
    expected = s.full_condition_rows.clone()
    assert torch.equal(s.video_latents[:48], expected)
    for step in range(4):
        advance(s, step)
    assert torch.equal(s.video_latents[:48], expected)


def test_replay_replaces_postupdate_not_preupdate_audio_state():
    s = MiniMaxH3StagedResolutionScheduler(config(cr_audio_mode="replay"))
    s.cr_audio_replay = torch.stack([torch.full((74, 2), i, dtype=torch.float32) for i in range(5)])
    prepare(s)
    advance(s, 0)
    assert torch.equal(s.audio_latents, s.cr_audio_replay[1])
    advance(s, 1)
    assert torch.equal(s.audio_latents, s.cr_audio_replay[2])
    advance(s, 2)
    assert not torch.equal(s.audio_latents, s.cr_audio_replay[3])


def test_three_low_steps_leave_one_full_step():
    s = prepare(MiniMaxH3StagedResolutionScheduler(config(changing_resolution_steps=[3])))
    for step in range(2):
        advance(s, step)
        assert not s.lifted
    advance(s, 2)
    assert s.lifted and (s.latent_height, s.latent_width) == (8, 12)
    advance(s, 3)


def test_sigma_bump_rescales_entire_remaining_video_schedule_and_resets():
    s = prepare(MiniMaxH3StagedResolutionScheduler(config(cr_sigma_bump=0.05)))
    original = s.video_sigmas.clone()
    advance(s, 0)
    advance(s, 1)
    ratio = (original[2] + 0.05) / original[2]
    torch.testing.assert_close(s.video_sigmas[2:], original[2:] * ratio)
    assert torch.equal(s.video_timesteps, 1 - s.video_sigmas[:-1])
    s.clear()
    assert torch.equal(s.video_sigmas, original)


def test_audio_freeze_schedule_keeps_initial_noise_until_switch():
    s = prepare(MiniMaxH3StagedResolutionScheduler(config(cr_audio_mode="freeze")))
    audio = s.audio_latents.clone()
    advance(s, 0)
    assert torch.equal(s.audio_latents, audio)
    advance(s, 1)
    assert torch.equal(s.audio_latents, audio)
    assert float(s.audio_sigmas[2]) == 1.0
    advance(s, 2)
    assert not torch.equal(s.audio_latents, audio)


def test_audio_renoise_does_not_modify_video_transition():
    a = prepare(MiniMaxH3StagedResolutionScheduler(config()))
    b = prepare(MiniMaxH3StagedResolutionScheduler(config(cr_audio_mode="renoise")))
    advance(a, 0)
    advance(b, 0)
    advance(a, 1)
    advance(b, 1)
    assert torch.equal(a.video_latents, b.video_latents)
    assert not torch.equal(a.audio_latents, b.audio_latents)


def test_schedule_ablations_cannot_silently_reuse_original_adaln_cache():
    with pytest.raises(ValueError, match="extended"):
        MiniMaxH3StagedResolutionScheduler(config(cr_sigma_bump=0.05, use_adaln_cache=True))


def test_blur_changes_only_video_and_keeps_full_canvas():
    a = prepare(MiniMaxH3StagedResolutionScheduler(config()))
    b = prepare(MiniMaxH3StagedResolutionScheduler(config(cr_upsample_blur=True)))
    for step in range(2):
        advance(a, step)
        advance(b, step)
    assert a.video_latents.shape == b.video_latents.shape
    assert torch.equal(a.audio_latents, b.audio_latents)
    assert torch.isfinite(b.video_latents).all()
    assert not torch.equal(a.video_latents, b.video_latents)


def test_mixed_grid_with_full_condition_rows_stays_aligned():
    s = prepare(
        MiniMaxH3StagedResolutionScheduler(config(resolution_rate=[0.375], cr_intermediate_rate=0.5, cr_keep_full_condition=True)),
        keyframe_anchors=("first",),
        condition_video_latents=[torch.randn(1, 2, 1, 8, 12)],
    )
    for step in range(4):
        assert s.layout.sequence_length == s.layout.token_tags.numel()
        assert s.video_latents.shape[0] == s.layout.video_indices.numel()
        advance(s, step)
    assert s.lifted


def test_intermediate_lift_uses_preupdate_clean_and_next_sigma():
    from lightx2v.models.networks.minimax_h3.packing import patchify_video_latents, unpatchify_video_tokens
    from lightx2v.models.schedulers.minimax_h3.changing_resolution import resize_spatial

    s = prepare(MiniMaxH3StagedResolutionScheduler(config(resolution_rate=[0.375], cr_intermediate_rate=0.5)))
    clean = s.video_latents + 0.2 * s.video_sigmas[0]
    clean = unpatchify_video_tokens(clean, s.num_latent_frames, s.latent_height, s.latent_width, channels=2)
    clean = patchify_video_latents(resize_spatial(clean, 4, 6, s.upsample_mode))
    generator = torch.Generator().set_state(s.lift_generator.get_state())
    noise = torch.randn(clean.shape, generator=generator)
    sigma = s.video_sigmas[1]
    expected = (1 - sigma) * clean + sigma * noise
    advance(s, 0)
    torch.testing.assert_close(s.video_latents, expected, rtol=0, atol=0)


def test_full_condition_option_is_exact_noop_for_t2av():
    a = prepare(MiniMaxH3StagedResolutionScheduler(config()))
    b = prepare(MiniMaxH3StagedResolutionScheduler(config(cr_keep_full_condition=True)))
    assert torch.equal(a.layout.position_ids, b.layout.position_ids)
    for step in range(4):
        advance(a, step)
        advance(b, step)
        assert torch.equal(a.layout.position_ids, b.layout.position_ids)
        assert torch.equal(a.video_latents, b.video_latents)
        assert torch.equal(a.audio_latents, b.audio_latents)


"""/mnt/afs_1/charles/codes/5090/LightX2V-main/.venv_h3_runtime/bin/python -m pytest /mnt/afs_1/charles/codes/5090/LightX2V-main/tests/test_h3_staged_resolution.py -q"""
