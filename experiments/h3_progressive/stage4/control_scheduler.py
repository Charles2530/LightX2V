"""Task-local controls to separate endpoint signal from suffix schedule effects."""

import math

import torch
import torch.nn.functional as F

from lightx2v.models.networks.minimax_h3.packing import patchify_video_latents, unpatchify_video_tokens
from lightx2v.models.schedulers.minimax_h3.changing_resolution import resize_spatial
from lightx2v.models.schedulers.minimax_h3.resampling import flow_predict_clean, flow_renoise
from lightx2v.models.schedulers.minimax_h3.scheduler import MiniMaxH3Scheduler
from lightx2v.models.schedulers.minimax_h3.staged_resolution import MiniMaxH3StagedResolutionScheduler


def gaussian_spatial(x, sigma):
    radius = math.ceil(3 * sigma)
    grid = torch.arange(-radius, radius + 1, device=x.device, dtype=torch.float32)
    kernel = torch.exp(-0.5 * (grid / sigma) ** 2)
    kernel /= kernel.sum()
    b, c, t, h, w = x.shape
    frames = x.permute(0, 2, 1, 3, 4).reshape(b * t, c, h, w)
    horizontal = kernel[None, None, None].expand(c, 1, 1, -1)
    vertical = kernel[None, None, :, None].expand(c, 1, -1, 1)
    frames = F.conv2d(F.pad(frames, (radius, radius, 0, 0), mode="replicate"), horizontal, groups=c)
    frames = F.conv2d(F.pad(frames, (0, 0, radius, radius), mode="replicate"), vertical, groups=c)
    return frames.reshape(b, t, c, h, w).permute(0, 2, 1, 3, 4).contiguous()


class SignalControlScheduler(MiniMaxH3StagedResolutionScheduler):
    def step_post(self):
        switching = not self.lifted and self.step_index + 1 == self.switch_step
        if not switching:
            return super().step_post()
        patch = tuple(self.config.get("patch_size", (1, 2, 2)))
        clean = flow_predict_clean(self.video_latents[self.num_condition_video_rows :], self.video_noise_pred[self.num_condition_video_rows :], self.video_sigmas[self.step_index])
        clean = unpatchify_video_tokens(clean, self.num_latent_frames, self.latent_height, self.latent_width, int(self.config.get("in_channels", 24)), patch)
        lowpass = float(self.config.get("cr_signal_lowpass", 0))
        if lowpass:
            clean = gaussian_spatial(clean, lowpass)
        if self.config.get("cr_signal_zero", False):
            clean.zero_()
        # Preserve low-step audio updates; video's discarded low-grid update
        # does not determine the lifted sample.
        MiniMaxH3Scheduler.step_post(self)
        index = self.step_index + 1
        lift_sigma = float(self.config.get("cr_lift_sigma", self.original_video_sigmas[index]))
        ratio = lift_sigma / self.original_video_sigmas[index]
        self.video_sigmas[index:] = self.original_video_sigmas[index:] * ratio
        self.video_sigmas[index] = lift_sigma
        self.video_timesteps.copy_(1 - self.video_sigmas[:-1])
        clean = patchify_video_latents(resize_spatial(clean, self.full_state["latent_height"], self.full_state["latent_width"], self.upsample_mode), patch)
        noise = torch.randn(self.full_noise_rows.shape, generator=self.lift_generator, dtype=torch.float32).to(clean.device)
        target = flow_renoise(clean, noise, self.video_sigmas[index])
        self.video_latents = torch.cat((self.full_condition_rows, target))
        for name, value in self.full_state.items():
            setattr(self, name, value)
        self.video_noise_pred = self.audio_noise_pred = None
        self.lifted = True


class SuffixControlScheduler(MiniMaxH3Scheduler):
    def prepare(self, *args, **kwargs):
        super().prepare(*args, **kwargs)
        start = 2
        noise = self.video_latents[self.num_condition_video_rows :]
        generator = torch.Generator(device="cpu").manual_seed(int(self.generator.initial_seed()) + 104729)
        # Pooled BUMP uses this independent stream's first full-row draw.
        fresh = torch.randn(noise.shape, generator=generator, dtype=torch.float32).to(noise.device)
        self.video_sigmas[start:] = self.video_sigmas.new_tensor([0.9463684558868408, 0.7360643744468689, 0])
        self.video_timesteps.copy_(1 - self.video_sigmas[:-1])
        multiplier = self.video_sigmas[start] if self.config.get("cr_suffix_scaled_noise", False) else 1.0
        self.video_latents[self.num_condition_video_rows :] = multiplier * fresh
        self.audio_latents[self.num_condition_audio_rows :] *= self.audio_sigmas[start]
        self.start_step_index = start
