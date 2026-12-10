"""Task-local high-low-high scheduler reusing H3 packing and clean lifts."""

import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "stage5/frontier"))
from schedule import apply_grid

from lightx2v.models.networks.minimax_h3.packing import patchify_video_latents, unpatchify_video_tokens
from lightx2v.models.schedulers.minimax_h3.changing_resolution import resize_spatial
from lightx2v.models.schedulers.minimax_h3.resampling import flow_predict_clean, flow_renoise
from lightx2v.models.schedulers.minimax_h3.scheduler import MiniMaxH3Scheduler
from lightx2v.models.schedulers.minimax_h3.staged_resolution import MiniMaxH3StagedResolutionScheduler


class HighLowHighScheduler(MiniMaxH3StagedResolutionScheduler):
    def __init__(self, config):
        MiniMaxH3Scheduler.__init__(self, config)
        apply_grid(self, config)
        self.rates = config["cr_grid_rates"]
        if len(self.rates) != self.infer_steps or self.rates[0] != 1 or self.rates[-1] != 1 or any(not 0 < r <= 1 for r in self.rates):
            raise ValueError("Expected one grid per step, full-resolution first and last")
        if self.scheduler_type != "euler" or config.get("feature_caching", "NoCaching") != "NoCaching":
            raise ValueError("High-low-high requires Euler without cross-step feature caching")
        bump = float(config.get("cr_hlh_bump", 0))
        if not 0 <= bump < float(self.video_sigmas[-3] - self.video_sigmas[-2]):
            raise ValueError("Bump must preserve a decreasing sigma schedule")
        self.video_sigmas[-2] += bump
        self.video_timesteps = 1 - self.video_sigmas[:-1]
        self.full_state = None
        self.keep_conditions = False

    def prepare(self, *args, **kwargs):
        MiniMaxH3Scheduler.prepare(self, *args, **kwargs)
        self.full_state = {k: getattr(self, k) for k in ("layout", "layout_cpu", "latent_height", "latent_width", "num_condition_video_rows")}
        self.full_condition_rows = self.video_latents[: self.num_condition_video_rows].clone()
        self.tags = self.layout_cpu.token_tags[self.layout_cpu.text_indices].clone()
        self.anchors = kwargs.get("keyframe_anchors", ())
        self.lift_generator = torch.Generator(device="cpu").manual_seed(int(self.generator.initial_seed()) + 104729)
        self.transitions = []
        self.lifted = True

    def step_post(self):
        index = self.step_index
        switching = index + 1 < self.infer_steps and self.rates[index] != self.rates[index + 1]
        if switching:
            n = self.num_condition_video_rows
            clean = flow_predict_clean(self.video_latents[n:], self.video_noise_pred[n:], self.video_sigmas[index])
            patch = tuple(self.config.get("patch_size", (1, 2, 2)))
            clean = unpatchify_video_tokens(clean, self.num_latent_frames, self.latent_height, self.latent_width, int(self.config.get("in_channels", 24)), patch)
            old_hw = [self.latent_height, self.latent_width]
        MiniMaxH3Scheduler.step_post(self)
        if switching:
            rate = self.rates[index + 1]
            height, width = [max(p, round(self.full_state[key] * rate / p) * p) for key, p in [("latent_height", patch[1]), ("latent_width", patch[2])]]
            mode = "area" if rate < self.rates[index] else "bicubic"
            clean = patchify_video_latents(resize_spatial(clean, height, width, mode), patch)
            noise = torch.randn(clean.shape, generator=self.lift_generator, dtype=torch.float32).to(clean.device)
            target = flow_renoise(clean, noise, self.video_sigmas[index + 1])
            if rate == 1:
                self.video_latents = torch.cat((self.full_condition_rows, target))
                for key, value in self.full_state.items():
                    setattr(self, key, value)
            else:
                self._set_grid(target, height, width)
            self.lifted = rate == 1
            self.video_noise_pred = self.audio_noise_pred = None
            self.transitions.append(
                dict(
                    after_step=index,
                    from_hw=old_hw,
                    to_hw=[height, width],
                    mode=mode,
                    next_video_sigma=float(self.video_sigmas[index + 1]),
                    next_audio_sigma=float(self.audio_sigmas[index + 1]),
                    audio_rows=self.audio_latents.shape[0],
                    condition_rows=self.num_condition_video_rows,
                )
            )

    def clear(self):
        MiniMaxH3Scheduler.clear(self)
        self.full_state = self.full_condition_rows = self.lift_generator = None
