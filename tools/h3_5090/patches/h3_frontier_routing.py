"""Opt-in H3 routing experiments. No checkpoint mutation or external controller."""

import json
from pathlib import Path

import torch
import triton

from lightx2v.common.ops.attn.utils.sla_util import get_block_map, mean_pool
from lightx2v.common.ops.attn.utils.sparge_util import block_map_incremental_lut_triton, sage2_block_sparse_attn


def direct_lut(q, k, ratio, bq=128, bk=64):
    # Same pooling, centering and unsorted top-k as the released router. Sort
    # ONLY the selected indices to preserve its exact accumulation order.
    pk = mean_pool(k - k.mean(dim=-2, keepdim=True), bk)
    pq = mean_pool(q, bq)
    scores = pq @ pk.transpose(-1, -2)
    n = scores.shape[-1]
    count = max(1, min(n, int(ratio * n)))
    ids = torch.topk(scores, count, dim=-1, sorted=False).indices.sort(dim=-1).values.to(torch.int32)
    compact = ids.clone()
    compact[..., 1:] = ids[..., 1:] - ids[..., :-1]
    counts = torch.full(ids.shape[:-1], count, dtype=torch.int32, device=q.device)
    return expand_lut(compact, n), counts, compact


def expand_lut(compact, n):
    result = torch.zeros((*compact.shape[:-1], n), device=compact.device, dtype=torch.int32)
    result[..., : compact.shape[-1]] = compact
    return result


_STATE = {
    "step": 0,
    "block": -1,
    "cache": {},
    "rows": [],
    "options": {},
    "generation": 0,
    "step_decisions": {},
    "step_features": {},
    "prev_step_feature": None,
}


def _step_features(q, k, previous):
    """Cheap step-level features for the untrained JEV proxy.

    The real JEV input is not available in this checkout.  We therefore use
    statistics that are already present at the first H3 attention call of a
    denoising step.  Audio/video variation is recorded as unavailable rather
    than fabricated; this keeps the proxy auditable.
    """
    # Slice before casting. Casting the full H3 sequence (and then discarding
    # almost all of it) adds seconds of device traffic and invalidates a
    # speed comparison. The proxy intentionally uses a small fixed sample.
    token_stride = max(1, q.shape[-2] // 256)
    channel_stride = max(1, q.shape[-1] // 16)
    qf = q[..., ::token_stride, ::channel_stride].float()
    kf = k[..., ::token_stride, ::channel_stride].float()
    q_rms = float(qf.square().mean().sqrt().item())
    k_rms = float(kf.square().mean().sqrt().item())
    q_var = float(qf.var(unbiased=False).item())
    k_var = float(kf.var(unbiased=False).item())
    # A bounded entropy proxy from a small token/head sample, avoiding a full
    # attention matrix. Lower values indicate a more concentrated route.
    q_pool = qf.mean(dim=-2)
    k_pool = kf.mean(dim=-2)
    logits = (q_pool * k_pool).sum(dim=-1)
    probs = torch.softmax(logits.float(), dim=-1)
    entropy = float((-(probs * probs.clamp_min(1e-8).log()).sum(dim=-1).mean()).item())
    feature = {
        "q_rms": q_rms,
        "k_rms": k_rms,
        "q_var": q_var,
        "k_var": k_var,
        "entropy_proxy": entropy,
        "audio_video_change": None,
        "audio_video_change_source": "unavailable_in_attention_hook",
        "sample_tokens": int(qf.shape[-2]),
        "sample_channels": int(qf.shape[-1]),
    }
    if previous is not None:
        scale = max(abs(previous["q_rms"]) + abs(previous["k_rms"]), 1e-6)
        feature["step_drift"] = float((abs(q_rms - previous["q_rms"]) + abs(k_rms - previous["k_rms"])) / scale)
        feature["entropy_delta"] = float(entropy - previous["entropy_proxy"])
    else:
        feature["step_drift"] = None
        feature["entropy_delta"] = None
    return feature


def _choose_step_ratio(step, feature, options):
    """Select one *sparsity* ratio for every block in a denoising step."""
    dense_ratio = float(options.get("dense_sparsity", 0.90))
    extra_sparse = float(options.get("extra_sparse_sparsity", 0.95))
    threshold = float(options.get("threshold", 0.15))
    # First and last steps retain the conservative ratio. Middle steps may use
    # the extra-sparse route only when the aggregate drift is small and the
    # route is concentrated. This mirrors the intended JEV role while keeping
    # the decision cost to one call per step.
    stable = feature.get("step_drift") is not None and feature["step_drift"] < threshold
    concentrated = feature["entropy_proxy"] <= float(options.get("entropy_threshold", 2.5))
    use_extra = step in (1, 2) and stable and concentrated
    return extra_sparse if use_extra else dense_ratio, {
        "step": int(step),
        "sparsity_ratio": extra_sparse if use_extra else dense_ratio,
        "reason": "stable_and_concentrated" if use_extra else "conservative_fallback",
        "threshold": threshold,
        "entropy_threshold": float(options.get("entropy_threshold", 2.5)),
    }


@torch.library.custom_op("h3_frontier::attention", mutates_args=(), device_types="cuda")
def attention(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, ratio: float, bq: int, bk: int, arch: str) -> torch.Tensor:
    s = _STATE
    opt = s["options"]
    block = s["block"]
    step = s["step"]
    # Refiner is text-only and not part of these experiments.
    if block < 0:
        mask, _, _ = get_block_map(q, k, ratio, bq, bk)
        lut, counts = block_map_incremental_lut_triton(mask)
        return sage2_block_sparse_attn(q, k, v, lut, counts, bq, bk, arch)
    mode = opt.get("mode", "direct")
    if mode in ("step_rule", "step_rule_t04"):
        if step not in s["step_decisions"]:
            feature = _step_features(q, k, s["prev_step_feature"])
            sparsity_ratio, decision = _choose_step_ratio(step, feature, opt)
            s["step_features"][str(step)] = feature
            s["step_decisions"][step] = {
                "sparsity_ratio": sparsity_ratio,
                "keep_ratio": 1.0 - sparsity_ratio,
                **decision,
            }
            s["prev_step_feature"] = feature
        keep_ratio = s["step_decisions"][step]["keep_ratio"]
        s["rows"].append(
            {
                "step": step,
                "block": block,
                "keep_ratio": keep_ratio,
                "reused": False,
                "drift": s["step_features"][str(step)].get("step_drift"),
                "length": q.shape[2],
                "generation": s["generation"],
                "decision_scope": "once_per_step_all_blocks",
            }
        )
        lut, counts, _ = direct_lut(q, k, keep_ratio, bq, bk)
        return sage2_block_sparse_attn(q, k, v, lut, counts, bq, bk, arch)
    sig = None
    drift = None
    old = s["cache"].get(block)
    if mode in ("reuse_guarded", "rule"):
        sig = torch.stack((q[:, :, ::1024, :].float(), k[:, :, ::1024, :].float())).contiguous()
        if old is not None and old["shape"] == tuple(q.shape):
            drift = ((sig - old["sig"]).square().sum() / old["sig"].square().sum().clamp_min(1e-10)).sqrt().item()
    if mode == "rule":
        # Explicit experimental heuristic, not a learned JEV controller.
        ratio = (1 - 0.95) if step in (1, 2) and drift is not None and drift < opt.get("threshold", 0.15) else (1 - 0.90)
    reuse = (
        mode in ("reuse_guarded", "reuse_forced")
        and step in (1, 2)
        and old is not None
        and old["shape"] == tuple(q.shape)
        and old["ratio"] == ratio
        and (mode == "reuse_forced" or drift is not None and drift < opt.get("threshold", 0.15))
    )
    if reuse:
        lut = expand_lut(old["compact"], triton.cdiv(k.shape[2], bk))
        counts = old["counts"]
    else:
        lut, counts, compact = direct_lut(q, k, ratio, bq, bk)
        if mode in ("reuse_guarded", "reuse_forced", "rule"):
            s["cache"][block] = {"shape": tuple(q.shape), "ratio": ratio, "sig": sig}
            if mode != "rule":
                s["cache"][block].update(compact=compact, counts=counts)
    s["rows"].append({"step": step, "block": block, "keep_ratio": ratio, "reused": reuse, "drift": drift, "length": q.shape[2], "generation": s["generation"]})
    return sage2_block_sparse_attn(q, k, v, lut, counts, bq, bk, arch)


@attention.register_fake
def _fake(q, k, v, ratio, bq, bk, arch):
    return torch.empty_like(q)


def install(config, output):
    import lightx2v.common.ops.attn.dynamic_sparse_attn as dyn
    from lightx2v.models.networks.minimax_h3.infer.transformer_infer import MiniMaxH3TransformerInfer
    from lightx2v.models.runners.minimax_h3.minimax_h3_runner import MiniMaxH3Runner
    from lightx2v.models.schedulers.minimax_h3.scheduler import MiniMaxH3Scheduler

    _STATE["options"] = dict(config["research_frontier_router"])
    dyn.dynamic_sparse_sage2 = attention
    original_run = MiniMaxH3TransformerInfer.run_block
    original_prepare = MiniMaxH3Scheduler.prepare
    original_segment = MiniMaxH3Runner.run_segment

    def run(self, block_idx, block, hidden_states, pre_infer_out):
        _STATE["step"] = int(self.scheduler.step_index)
        _STATE["block"] = int(block_idx)
        try:
            return original_run(self, block_idx, block, hidden_states, pre_infer_out)
        finally:
            _STATE["block"] = -1

    def prepare(self, *args, **kwargs):
        _STATE["cache"].clear()
        _STATE["rows"].clear()
        _STATE["step_decisions"].clear()
        _STATE["step_features"].clear()
        _STATE["prev_step_feature"] = None
        _STATE["block"] = -1
        _STATE["generation"] += 1
        return original_prepare(self, *args, **kwargs)

    def segment(self, *args, **kwargs):
        try:
            return original_segment(self, *args, **kwargs)
        finally:
            if _STATE["rows"]:
                path = Path(output) / f"routing_generation{_STATE['generation']}.json"
                path.write_text(json.dumps(_STATE["rows"], indent=2) + "\n")
            if _STATE["step_decisions"]:
                path = Path(output) / f"step_controller_generation{_STATE['generation']}.json"
                path.write_text(
                    json.dumps(
                        {
                            "controller": "untrained_step_rule_proxy",
                            "decision_scope": "once_per_denoising_step_all_blocks",
                            "features": _STATE["step_features"],
                            "decisions": {str(k): v for k, v in _STATE["step_decisions"].items()},
                            "audio_video_change": "unavailable_in_attention_hook",
                            "fallback": "fixed_dense_sparsity_ratio_when_features_or_policy_are unavailable",
                        },
                        indent=2,
                    )
                    + "\n"
                )
            _STATE["cache"].clear()

    MiniMaxH3TransformerInfer.run_block = run
    MiniMaxH3Scheduler.prepare = prepare
    MiniMaxH3Runner.run_segment = segment
