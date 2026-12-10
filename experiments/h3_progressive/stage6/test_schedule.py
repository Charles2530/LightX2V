"""CPU contracts for initial full step, clean transitions and AV conditions."""

from unittest.mock import patch

import pytest
import torch
from schedule_hlh import HighLowHighScheduler

from lightx2v.models.networks.minimax_h3.packing import patchify_video_latents, unpatchify_video_tokens
from lightx2v.models.schedulers.minimax_h3.changing_resolution import resize_spatial
from lightx2v.models.schedulers.minimax_h3.scheduler import MiniMaxH3Scheduler, _make_schedule


def config(rates=(1, 0.5, 0.5, 1), bump=0):
    return dict(
        infer_steps=len(rates),
        scheduler_type="euler",
        in_channels=2,
        audio_in_channels=2,
        video_flow_shift=6.0,
        audio_flow_shift=3.0,
        cr_grid_rates=list(rates),
        cr_stage5_indices=[0, 1, 2, 3, 4] if len(rates) == 4 else [0, 1, 3, 4],
        cr_hlh_bump=bump,
    )


@pytest.fixture(autouse=True)
def cpu():
    with patch("lightx2v.models.schedulers.minimax_h3.scheduler.AI_DEVICE", "cpu"):
        yield


def prepare(s, **kwargs):
    s.prepare(9, 22, 128, 192, torch.ones(3, dtype=torch.long), **kwargs)
    return s


def advance(s, i):
    s.step_pre(i)
    s.video_noise_pred = torch.full_like(s.video_latents, 0.2)
    s.audio_noise_pred = torch.full_like(s.audio_latents, -0.1)
    s.step_post()


@pytest.mark.parametrize("rates", [(1, 0.5, 0.5, 1), (1, 0.75, 0.5, 1), (1, 0.75, 0.75, 1), (1, 0.5, 1)])
def test_grid_audio_and_full_first_step(rates):
    s = prepare(HighLowHighScheduler(config(rates)))
    ref = prepare(MiniMaxH3Scheduler(config(rates)))
    ref.video_sigmas = s.video_sigmas.clone()
    ref.audio_sigmas = s.audio_sigmas.clone()
    ref.video_timesteps = s.video_timesteps.clone()
    ref.audio_timesteps = s.audio_timesteps.clone()
    assert torch.equal(s.video_latents, ref.video_latents)
    original_audio_shape = s.audio_latents.shape
    for i, rate in enumerate(rates):
        expected = (max(2, round(8 * rate / 2) * 2), max(2, round(12 * rate / 2) * 2))
        assert (s.latent_height, s.latent_width) == expected
        advance(s, i)
        advance(ref, i)
        assert s.audio_latents.shape == original_audio_shape
        assert torch.equal(s.audio_latents, ref.audio_latents)
    assert (s.latent_height, s.latent_width) == (8, 12)


def test_drop_uses_preupdate_clean_and_fresh_noise():
    s = prepare(HighLowHighScheduler(config()))
    clean = s.video_latents + 0.2 * s.video_sigmas[0]
    clean = unpatchify_video_tokens(clean, s.num_latent_frames, 8, 12, 2)
    clean = patchify_video_latents(resize_spatial(clean, 4, 6, "area"))
    noise = torch.randn(clean.shape, generator=torch.Generator().manual_seed(9 + 104729))
    expected = (1 - s.video_sigmas[1]) * clean + s.video_sigmas[1] * noise
    advance(s, 0)
    assert torch.equal(s.video_latents, expected)


@pytest.mark.parametrize("bump", [0, 0.05, 0.1])
def test_exact_sigmas_and_bump_only_final_video(bump):
    s = HighLowHighScheduler(config(bump=bump))
    v, _ = _make_schedule(4, 6.0, "cpu")
    a, _ = _make_schedule(4, 3.0, "cpu")
    v[-2] += bump
    assert torch.equal(s.video_sigmas, v)
    assert torch.equal(s.audio_sigmas, a)
    before = s.video_sigmas.clone()
    for _ in range(2):
        prepare(s)
        for i in range(4):
            advance(s, i)
        s.clear()
        assert torch.equal(s.video_sigmas, before)


@pytest.mark.parametrize("anchors", [("first",), ("first", "last")])
def test_conditions_downsample_and_restore_exact(anchors):
    conditions = [torch.randn(1, 2, 1, 8, 12) for _ in anchors]
    s = prepare(HighLowHighScheduler(config()), keyframe_anchors=anchors, condition_video_latents=conditions)
    original = s.full_condition_rows.clone()
    full_layout = s.layout_cpu
    advance(s, 0)
    assert s.num_condition_video_rows == len(anchors) * 6
    low = patchify_video_latents(resize_spatial(unpatchify_video_tokens(original, len(anchors), 8, 12, 2), 4, 6, "area"))
    assert torch.equal(s.video_latents[: s.num_condition_video_rows], low)
    advance(s, 1)
    advance(s, 2)
    assert torch.equal(s.video_latents[: s.num_condition_video_rows], original)
    assert s.layout_cpu is full_layout


def test_window_adapter_matches_current_head_pipeline_and_limits_inflight():
    from window import install

    from lightx2v.common.ops.attn.ulysses_attn import UlyssesAttnWeight

    world, heads, width, local = 2, 8, 2, 2
    tracker = dict(live=0, peak=0)

    class Work:
        def __init__(self):
            self.pending = True
            tracker["live"] += 1
            tracker["peak"] = max(tracker["peak"], tracker["live"])

        def wait(self):
            if self.pending:
                tracker["live"] -= 1
                self.pending = False

    class Prepost:
        def pack_qkv(self, q, k, v, world_size, quant_scheme, qkv_fusion, head_index):
            return ("qkv", head_index)

        def unpack_qkv(self, exchange, q, k, v, aq, ak, av, rank, world_size, aux_first, head_index):
            out = torch.full((world * local, 1, width), float(head_index + 1))
            return out, out, out

        def pack_attn(self, output, *args):
            return ("attn", output.clone())

        def unpack_attn(self, exchange, *args):
            return exchange.reshape(local, world * width)

    class Attention:
        def apply(self, q, k, v, **kwargs):
            return q + k + v

    def exchange(packed, *args):
        return packed[1], [Work()] if packed[0] == "qkv" else []

    q = torch.ones(local, heads, width)
    arguments = dict(
        prepost=Prepost(),
        a2a=None,
        q=q,
        k=q,
        v=q,
        aux_q=None,
        aux_k=None,
        aux_v=None,
        attention_module=Attention(),
        seq_p_group=None,
        quant_scheme="fp8",
        qkv_fusion=True,
        aux_first=True,
        world_size=world,
        rank=0,
        attention_kwargs={},
        valid_seq_len=world * local,
        head_group_size=1,
    )
    original = UlyssesAttnWeight._apply_head_pipeline
    try:
        with patch.object(UlyssesAttnWeight, "_exchange_packed_async", side_effect=exchange):
            expected = original(**arguments)
            tracker.update(live=0, peak=0)
            install(2)
            actual = UlyssesAttnWeight._apply_head_pipeline(**arguments)
            assert torch.equal(actual[0], expected[0])
            assert actual[1] is expected[1] is None
            assert tracker["peak"] <= 2 and tracker["live"] == 0
    finally:
        UlyssesAttnWeight._apply_head_pipeline = staticmethod(original)


"""/mnt/afs_1/charles/codes/5090/LightX2V-main/.venv_h3_runtime/bin/python -m pytest /mnt/afs_1/charles/codes/5090/LightX2V-main/experiments/h3_progressive/stage6/test_schedule.py -q"""
