"""External scheduler: retain native support/packing; no future data loaded."""

import time

import torch
from features import features, predict, risk_features

from lightx2v.models.schedulers.minimax_h3.token_saturation import MiniMaxH3TokenSaturationScheduler as Native


def device_model(model, device):
    return {k: (v.to(device) if torch.is_tensor(v) else device_model(v, device) if isinstance(v, dict) else v) for k, v in model.items()}


class HistoryScheduler(Native):
    def __init__(self, config, method, models=None, projections=None, fixed_masks=None):
        self.method = method
        self.models = models or {}
        self.projections = projections
        self.fixed_masks = fixed_masks
        super().__init__(config)
        self.measurements = []
        self.records = []
        self.policy_seconds = 0.0
        self.pack_seconds = 0.0

    def prepare(self, *args, **kwargs):
        super().prepare(*args, **kwargs)
        self.history = []
        self.measurements = []
        self.records = []
        self.policy_seconds = 0.0
        self.pack_seconds = 0.0
        self.freeze_at = torch.full_like(self.frozen, 4, dtype=torch.long)

    def step_pre(self, step_index, **kwargs):
        torch.cuda.synchronize()
        start = time.perf_counter()
        super().step_pre(step_index, **kwargs)
        torch.cuda.synchronize()
        self.pack_seconds += time.perf_counter() - start
        self.measurements.append({"forward": step_index + 1, "active": len(self.active_ids), "support": len(self.context_ids), "frozen_before": int(self.frozen.sum())})

    def _verify(self, draft):
        k = self.step_index + 1
        full = self.target_rows.float().clone()
        full[self.active_ids] = draft
        self.history.append(full)
        before = self.frozen.clone()
        if self.fixed_masks is None or k not in [2, 3]:
            super()._verify(draft)
        else:
            native = self.fixed_masks["native"][k].to(full.device) & ~self.frozen
            self.target_rows[native] = full[native].to(self.target_rows.dtype)
            self.frozen[native] = True
        original_new = self.frozen & ~before
        self.freeze_at[original_new] = k
        if k not in [2, 3]:
            return
        torch.cuda.synchronize()
        started = time.perf_counter()
        delta = torch.zeros_like(full)
        score = torch.full((len(full),), float("inf"), device=full.device)
        if self.method != "freeze" and self.method != "A_matched":
            model = self.models[k]
            x = features(self.history, k, self.grid_shape, self.condition_rows, self.video_sigmas[self.step_index], self.method[0], self.projections)
            delta = predict(x, model)
            score = predict(risk_features(full, self.history[k - 2], delta), model["risk_model"]).flatten()
        if self.fixed_masks is not None:
            chosen = self.fixed_masks["extra"][k].to(full.device) & ~self.frozen
        elif self.method == "freeze":
            chosen = torch.zeros_like(self.frozen)
        else:
            chosen = (score <= self.models[k]["calibration"]["score_threshold"]) & ~self.frozen
        # Keep baseline cap for native commits, allow at most 80% in extra-commit study.
        # Native bucket rounding prevents micro-row savings being counted as real savings.
        candidates = chosen.nonzero().flatten()
        old_max = self.max_ratio
        self.max_ratio = 0.8
        count = len(candidates) if self.fixed_masks is not None else self._capped_count(int(self.frozen.sum()), len(candidates))
        self.max_ratio = old_max
        if len(candidates) > count:
            candidates = candidates[:count] if self.fixed_masks is not None else candidates[score[candidates].argsort(stable=True)[:count]]
        chosen = torch.zeros_like(self.frozen)
        chosen[candidates] = True
        self.target_rows[chosen] = (full[chosen] + delta[chosen]).to(self.target_rows.dtype)
        self.frozen[chosen] = True
        self.freeze_at[chosen] = k
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - started
        self.policy_seconds += elapsed
        self.measurements[-1].update(
            native_new=int(original_new.sum()),
            extra_new=int(chosen.sum()),
            direct=int(original_new.sum()) + (int(chosen.sum()) if self.method == "A_matched" else 0),
            repair=int(chosen.sum()) if self.method != "A_matched" else 0,
            frozen_after=int(self.frozen.sum()),
            policy_seconds=elapsed,
        )
        self.records.append(
            {
                "k": k,
                "remaining": (~self.frozen).clone(),
                "native_new": original_new.clone(),
                "extra_new": chosen.clone(),
                "draft": full.clone(),
                "predicted_delta": delta.clone(),
                "risk_score": score.clone(),
            }
        )
