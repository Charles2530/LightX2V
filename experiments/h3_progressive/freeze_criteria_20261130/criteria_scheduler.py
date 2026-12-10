"""Matched-budget H3 freeze criteria, inheriting native packing and context rows."""

import math
import time

import torch

from lightx2v.models.schedulers.minimax_h3.scheduler import MiniMaxH3Scheduler
from lightx2v.models.schedulers.minimax_h3.token_saturation import MiniMaxH3TokenSaturationScheduler


class CriteriaScheduler(MiniMaxH3TokenSaturationScheduler):
    def __init__(self, config, strategy, budget, infer_probe):
        self.strategy = strategy
        self.budget = float(budget)
        self.infer_probe = infer_probe
        super().__init__(config)
        self.measurements = []
        self.probe_seconds = 0.0
        self.probe_forwards = 0
        self.records_to_save = []

    def prepare(self, *args, **kwargs):
        super().prepare(*args, **kwargs)
        self.measurements = []
        self.records_to_save = []
        self.probe_seconds = 0.0
        self.probe_forwards = 0
        total = self.frozen.numel()
        # Use native bucket rounding for both cuts, identically for all methods.
        target = self._capped_count(0, total)
        lo, hi = 0.0, self.budget
        for _ in range(48):
            p = (lo + hi) / 2
            first = self._capped_count(0, int(p * total))
            second = self._capped_count(first, int(p * (total - first)))
            if first + second >= target:
                hi = p
            else:
                lo = p
        p = math.nextafter(hi, 1.0)
        first = self._capped_count(0, int(p * total))
        second = self._capped_count(first, int(p * (total - first)))
        assert first + second == target
        self.freeze_counts = {1: first, 2: first + second}
        self.per_active_fraction = p

    def step_pre(self, step_index, **kwargs):
        super().step_pre(step_index, **kwargs)
        self.measurements.append(
            {"forward": int(step_index) + 1, "active_rows": int(self.active_ids.numel()), "context_rows": int(self.context_ids.numel()), "frozen_before": float(self.frozen.float().mean())}
        )

    def _probes(self, draft):
        """Four next-sigma re-noise/one-forward predictions; restore every field."""
        original = self.__dict__.copy()
        next_index = self.step_index + 1
        active_ids = self.active_ids
        video_sigma = self.video_sigmas[next_index]
        audio_sigma = self.audio_sigmas[next_index]
        # Recover current clean audio draft from the just-completed Euler update.
        audio_draft = self.audio_latents.float() + audio_sigma * self.audio_noise_pred.float()
        condition_audio = self.num_condition_audio_rows
        outputs = []
        torch.cuda.synchronize()
        started = time.perf_counter()
        try:
            for branch in range(4):
                generator = torch.Generator(device=draft.device).manual_seed(420000 + 1000 * next_index + branch)
                # Full-grid noise gives the same token the same noise across policies.
                noise = torch.randn(self.target_rows.shape, generator=generator, device=draft.device)
                audio_noise = torch.randn(self.audio_latents.shape, generator=generator, device=draft.device)
                self.target_rows = original["target_rows"].clone()
                self.target_rows[active_ids] = (1 - video_sigma) * draft + video_sigma * noise[active_ids]
                self.audio_latents = original["audio_latents"].clone()
                self.audio_latents[condition_audio:] = (1 - audio_sigma) * audio_draft[condition_audio:] + audio_sigma * audio_noise[condition_audio:]
                self._pack_rows(next_index)
                MiniMaxH3Scheduler.step_pre(self, next_index)
                self.infer_probe()
                rows = slice(self.active_start, self.active_start + len(active_ids))
                outputs.append((self.video_latents[rows].float() + video_sigma * self.video_noise_pred[rows].float()).clone())
            predictions = torch.stack(outputs)
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - started
        finally:
            self.__dict__.clear()
            self.__dict__.update(original)
        return predictions, elapsed

    def _verify(self, draft):
        step = self.step_index
        if step not in self.verify_steps:
            return
        scale = self._scale(draft)
        adjacent = (draft - self.prev_draft[self.active_ids]).norm(dim=1) / scale
        predictions = None
        if self.strategy in ("B", "C", "D"):
            predictions, elapsed = self._probes(draft)
            self.probe_seconds += elapsed
            self.probe_forwards += 4
        if self.strategy == "B":
            raw = predictions.var(dim=0, unbiased=True).sum(dim=1) / scale.square()
        elif self.strategy == "C":
            raw = (predictions - draft).square().sum(dim=2).mean(dim=0) / scale.square()
        else:
            raw = adjacent
        full_score = torch.zeros_like(self.frozen, dtype=torch.float32)
        full_score[self.active_ids] = raw
        smoothed = self._masked_smooth(full_score, ~self.frozen)
        count = self.freeze_counts[step] - int(self.frozen.sum())
        chosen_positions = smoothed[self.active_ids].argsort(stable=True)[:count]
        chosen = self.active_ids[chosen_positions]
        commit = draft if self.strategy != "D" else predictions.mean(dim=0)
        self.target_rows[chosen] = commit[chosen_positions].to(self.target_rows.dtype)
        self.frozen[chosen] = True
        self.measurements[-1].update(
            frozen_new=len(chosen),
            frozen_after=float(self.frozen.float().mean()),
            probe_seconds_cumulative=self.probe_seconds,
            score_q10_q50_q90=torch.quantile(raw, torch.tensor([0.1, 0.5, 0.9], device=raw.device)).tolist(),
            score_threshold=float(smoothed[chosen].max()) if len(chosen) else None,
        )
        self.records_to_save.append(
            {
                "forward": step + 1,
                "active_ids": self.active_ids.cpu().clone(),
                "raw_score": raw.cpu(),
                "smoothed_score": smoothed[self.active_ids].cpu(),
                "chosen_ids": chosen.cpu(),
                "frozen_mask": self.frozen.cpu().clone(),
                "committed": commit[chosen_positions].cpu(),
                "draft_at_commit": draft[chosen_positions].cpu(),
                "probe_mean": None if predictions is None else predictions.mean(dim=0).cpu(),
            }
        )

    def step_post(self):
        super().step_post()
        if self.measurements:
            self.measurements[-1].setdefault("frozen_after", float(self.frozen.float().mean()))
