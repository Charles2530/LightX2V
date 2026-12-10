"""First-step confirmation and sparse trusted-context guidance; inherits native packing."""

import time

import torch
from candidates import candidates, predict, verifier_features

from lightx2v.models.schedulers.minimax_h3.token_saturation import MiniMaxH3TokenSaturationScheduler as Native


class ContextScheduler(Native):
    def __init__(self, config, strategy, parameters=None, models=None, verifiers=None, source="native", oracle=None):
        self.strategy = strategy
        self.parameters = parameters or {}
        self.models = models or {}
        self.verifiers = verifiers or {}
        self.source = source
        self.oracle = oracle
        self.guide_layers = tuple(self.parameters.get("guide_layers", [24, 25]))
        self.guide_beta = float(self.parameters.get("guide_beta", 0))
        self.guide_mode = "B1"
        self.guide_enabled = False
        super().__init__(config)

    def prepare(self, *args, **kwargs):
        super().prepare(*args, **kwargs)
        self.history = []
        self.curve = []
        self.records = []
        self.confidence = torch.zeros_like(self.frozen, dtype=torch.float32)
        self.freeze_at = torch.full_like(self.frozen, 4, dtype=torch.long)
        self.policy_s = 0.0
        self.pack_s = 0.0
        self.guide_setup_s = 0.0
        self.match_correct_s = 0.0
        self.verification_s = 0.0

    def _verify(self, draft):
        k = self.step_index + 1
        full = self.target_rows.float().clone()
        full[self.active_ids] = draft
        self.history.append(full)
        before = self.frozen.clone()
        first = torch.zeros_like(before)
        native = torch.zeros_like(before)
        torch.cuda.synchronize()
        start = time.perf_counter()
        if k == 1 and (self.strategy in ["first", "joint", "A1"] or self.source == "first"):
            method = "A1" if self.strategy == "A1" else self.parameters.get("first_method", "A2_adaptive")
            cstart = time.perf_counter()
            values, match, scale = candidates(self.history, k, self.condition_rows, self.grid_shape, self.models.get(k) if method in ["A3", "A4", "A5"] else None)
            torch.cuda.synchronize()
            self.match_correct_s += time.perf_counter() - cstart
            vstart = time.perf_counter()
            vf = verifier_features(full, None, values[method], match, scale)
            score = vf[:, 4] if method == "A1" else predict(vf, self.verifiers[k][method]).flatten()
            cut = float(self.parameters.get("thresholds", {}).get(str(k), {}).get(method, [-1e9] * 3)[self.parameters.get("point", 1)])
            torch.cuda.synchronize()
            self.verification_s += time.perf_counter() - vstart
            eligible = (score <= cut) & ~self.frozen
            # Native active-row rounding, cap and score order maintained.
            ids = eligible.nonzero().flatten()
            count = self._capped_count(0, len(ids))
            ids = ids[score[ids].argsort(stable=True)[:count]]
            first[ids] = True
            self.target_rows[ids] = values[method][ids].to(self.target_rows.dtype)
            self.frozen[ids] = True
            self.freeze_at[ids] = k
            self.confidence[ids] = torch.exp(-score[ids].clamp_min(0) / max(float(self.parameters.get("tolerances", {}).get(str(k), [0.01] * 3)[self.parameters.get("point", 1)]), 1e-6))
        elif k in [2, 3]:
            if self.source in ["oracle", "oracle_perfect"] and k == 2:
                err = (full - self.oracle.to(full.device)).square().mean(1) / (full.norm(dim=1).median().square() / 96)
                tol = self.parameters.get("tolerances", {}).get(str(k), [0.01] * 3)[self.parameters.get("point", 1)]
                ids = ((err <= tol) & ~self.frozen).nonzero().flatten() if self.source == "oracle" else (~self.frozen).nonzero().flatten()
                count = self._capped_count(0, len(ids))
                ids = ids[err[ids].argsort(stable=True)[:count]]
                native[ids] = True
                self.target_rows[ids] = full[ids] if self.source == "oracle" else self.oracle.to(full.device)[ids]
                self.frozen[ids] = True
                self.confidence[ids] = torch.exp(-err[ids] / max(tol, 1e-6)) if self.source == "oracle" else 1.0
                self.freeze_at[ids] = k
            elif self.source != "first" or self.strategy in ["first", "joint"]:
                score = (draft - self.prev_draft[self.active_ids]).norm(dim=1) / self._scale(draft)
                super()._verify(draft)
                native = self.frozen & ~before
                fullscore = torch.zeros_like(self.confidence)
                fullscore[self.active_ids] = score
                self.confidence[native] = (1 + fullscore[native] / self.tau_stab).reciprocal()
                self.freeze_at[native] = k
            # Guided method may accept extraU only using calibrated decision-visible verification.
            if k == 3 and self.strategy in ["guide", "joint", "verify"] and self.parameters.get("enable_extra_verify", False):
                method = "A0"
                values, match, scale = candidates(self.history, k, self.condition_rows, self.grid_shape)
                vf = verifier_features(full, self.history[k - 2], full, match, scale)
                score = predict(vf, self.verifiers[k][method]).flatten()
                cut = self.parameters.get("guided_verifier_thresholds", self.parameters["thresholds"][str(k)][method])[self.parameters.get("point", 1)]
                ids = ((score <= cut) & ~self.frozen).nonzero().flatten()
                count = self._capped_count(int(self.frozen.sum()), len(ids))
                ids = ids[score[ids].argsort(stable=True)[:count]]
                self.target_rows[ids] = full[ids]
                self.frozen[ids] = True
                self.freeze_at[ids] = k
                self.confidence[ids] = torch.exp(-score[ids].clamp_min(0))
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        self.policy_s += elapsed
        self.curve[-1].update(first_new=int(first.sum()), native_new=int(native.sum()), committed_after=int(self.frozen.sum()), policy_s=elapsed)
        if k in [1, 2, 3]:
            self.records.append(
                {
                    "k": k,
                    "draft": full.clone(),
                    "first_new": first.clone(),
                    "native_new": native.clone(),
                    "committed": self.frozen.clone(),
                    "confidence": self.confidence.clone(),
                    "condition": self.condition_rows.clone(),
                    "submitted_rows": self.target_rows.clone(),
                }
            )

    def setup_guidance(self, mode=None, beta=None, layers=None):
        if mode is not None:
            self.guide_mode = mode
        if beta is not None:
            self.guide_beta = float(beta)
        if layers is not None:
            self.guide_layers = tuple(layers)
        self.guide_enabled = self.step_index == 2 and self.guide_beta != 0 and (self.strategy in ["guide", "joint", "pilot"]) and len(self.context_ids) > 0
        self.guide_bias = torch.zeros(self.layout.sequence_length, device=self.frozen.device, dtype=torch.float32)
        self.guide_queries = torch.zeros(self.layout.sequence_length, device=self.frozen.device, dtype=torch.int32)
        cv = self.layout.num_condition_video_rows
        active_positions = self.layout.video_indices[cv : cv + len(self.active_ids)]
        self.guide_queries[active_positions] = 1
        if not self.guide_enabled:
            return
        context_positions = self.layout.video_indices[cv + len(self.active_ids) :]
        conf = self.confidence[self.context_ids]
        if self.guide_mode == "B2":
            conf = torch.ones_like(conf) * conf.mean()
        elif self.guide_mode == "B3":
            conf = conf.roll(max(1, len(conf) // 3))
        elif self.guide_mode == "B4":
            # Match source locations to closest available active grid locations, deterministic, no future labels.
            n = len(context_positions)
            ids = self.active_ids
            source = self.context_ids
            index = torch.searchsorted(ids, source).clamp_max(len(ids) - 1)
            chosen = ids[index]
            unique = torch.unique(chosen, sorted=True)
            if len(unique) < n:
                remaining = ids[~torch.isin(ids, unique)]
                unique = torch.cat([unique, remaining[: n - len(unique)]])
            positions = torch.searchsorted(ids, unique[:n])
            context_positions = active_positions[positions]
            conf = conf[: len(context_positions)]
        self.guide_bias[context_positions] = self.guide_beta * conf

    def step_pre(self, step_index, **kwargs):
        torch.cuda.synchronize()
        s = time.perf_counter()
        super().step_pre(step_index, **kwargs)
        torch.cuda.synchronize()
        self.pack_s += time.perf_counter() - s
        self.curve.append({"forward": step_index + 1, "active_rows": len(self.active_ids), "context_rows": len(self.context_ids), "frozen_before": int(self.frozen.sum())})
        s = time.perf_counter()
        self.setup_guidance()
        torch.cuda.synchronize()
        self.guide_setup_s += time.perf_counter() - s
