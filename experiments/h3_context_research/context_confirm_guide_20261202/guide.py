"""Sparse-mask-preserving additive logit reweighting, external inference hook.
Native Sage2 output + (biased quantized-QK attention - unbiased same attention).
Both corrections use the exact original SLA mask and quantized QK. beta0 bypass
is bitwise native. Float32 accumulation of correction PV differs from native
FP8 PV; recorded explicitly, tested against masked softmax difference.
"""

import math

import torch
import triton
import triton.language as tl

TIMINGS = []


@triton.jit
def correction_kernel(
    Q, K, V, QS, KS, LUT, COUNT, BIAS, QUERY, OUT, L: tl.constexpr, H: tl.constexpr, D: tl.constexpr, QB: tl.constexpr, KB: tl.constexpr, NQB: tl.constexpr, NKB: tl.constexpr, M: tl.constexpr = 32
):
    m = tl.program_id(0)
    h = tl.program_id(1)
    qblock = (m * M) // QB
    ii = m * M + tl.arange(0, M)
    jj = tl.arange(0, KB)
    dd = tl.arange(0, D)
    q = tl.load(Q + h * L * D + ii[:, None] * D + dd[None, :], ii[:, None] < L, 0)
    qs = tl.load(QS + h * NQB + qblock)
    active = tl.load(QUERY + ii, ii < L, 0)
    count = tl.load(COUNT + h * NQB + qblock)
    ma = tl.full((M,), -float("inf"), tl.float32)
    mb = ma
    la = tl.zeros((M,), tl.float32)
    lb = la
    aa = tl.zeros((M, D), tl.float32)
    ab = aa
    for block in range(count):
        index = tl.load(LUT + (h * NQB + qblock) * NKB + block)
        kk = index * KB + jj
        key = tl.load(K + h * L * D + kk[None, :] * D + dd[:, None], kk[None, :] < L, 0)
        ks = tl.load(KS + h * NKB + index)
        logits = tl.dot(q, key).to(tl.float32) * (qs * ks / math.sqrt(D) * 1.4426950408889634)
        logits = tl.where(kk[None, :] < L, logits, -float("inf"))
        bias = tl.load(BIAS + kk, kk < L, 0) * 1.4426950408889634
        guided = logits + tl.where(active[:, None] > 0, bias[None, :], 0.0)
        va = tl.load(V + h * L * D + kk[:, None] * D + dd[None, :], kk[:, None] < L, 0)
        na = tl.maximum(ma, tl.max(logits, 1))
        nb = tl.maximum(mb, tl.max(guided, 1))
        pa = tl.exp2(logits - na[:, None])
        pb = tl.exp2(guided - nb[:, None])
        xa = tl.exp2(ma - na)
        xb = tl.exp2(mb - nb)
        aa = aa * xa[:, None] + tl.dot(pa.to(va.dtype), va)
        ab = ab * xb[:, None] + tl.dot(pb.to(va.dtype), va)
        la = la * xa + tl.sum(pa, 1)
        lb = lb * xb + tl.sum(pb, 1)
        ma = na
        mb = nb
    delta = ab / lb[:, None] - aa / la[:, None]
    tl.store(OUT + h * L * D + ii[:, None] * D + dd[None, :], delta, ii[:, None] < L)


def sparse_correction(q, k, v, sparse_map, bias, queries, qb=128, kb=64):
    from lightx2v.common.ops.attn.utils.sparge_util import block_map_ordinal_lut_triton, quantize_qk_blocks

    qi, qs = quantize_qk_blocks(q, None, qb)
    ki, ks = quantize_qk_blocks(k, k.mean(-2, keepdim=True), kb)
    lut, count = block_map_ordinal_lut_triton(sparse_map)
    _, h, length, d = q.shape
    out = torch.empty_like(q)
    correction_kernel[(triton.cdiv(length, 32), h)](
        qi, ki, v, qs, ks, lut, count, bias, queries, out, length, h, d, qb, kb, triton.cdiv(length, qb), triton.cdiv(length, kb), num_warps=4, num_stages=2
    )
    return out


@torch.library.custom_op("h3_context::guided_sage", mutates_args=(), device_types="cuda")
def guided_sage(q: torch.Tensor, k: torch.Tensor, v: torch.Tensor, bias: torch.Tensor, queries: torch.Tensor, ratio: float, qb: int, kb: int, arch: str) -> torch.Tensor:
    from lightx2v.common.ops.attn.utils.sla_util import get_block_map
    from lightx2v.common.ops.attn.utils.sparge_util import block_map_incremental_lut_triton, sage2_block_sparse_attn

    sparse_map, _, _ = get_block_map(q, k, topk_ratio=ratio, BLKQ=qb, BLKK=kb)
    lut, count = block_map_incremental_lut_triton(sparse_map)
    base = sage2_block_sparse_attn(q, k, v, lut, count, qb, kb, arch)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    start.record()
    result = base + sparse_correction(q, k, v, sparse_map, bias, queries, qb, kb)
    end.record()
    TIMINGS.append((start, end))
    return result


@guided_sage.register_fake
def fake(q, k, v, bias, queries, ratio, qb, kb, arch):
    return torch.empty_like(q)


def install():
    from lightx2v.common.ops.attn.dynamic_sparse_attn import DynamicSparseAttnWeight

    original = DynamicSparseAttnWeight.apply_sage2

    def apply(self, q, k, v, cu_seqlens_q=None, cu_seqlens_kv=None, max_seqlen_q=None, max_seqlen_kv=None, **kwargs):
        scheduler = kwargs.get("scheduler")
        block = kwargs.get("block_idx", -1)
        if scheduler is None or not getattr(scheduler, "guide_enabled", False) or scheduler.step_index != 2 or block not in scheduler.guide_layers:
            return original(self, q, k, v, cu_seqlens_q, cu_seqlens_kv, max_seqlen_q, max_seqlen_kv, **kwargs)
        q = q.unsqueeze(0).transpose(1, 2).contiguous()
        k = k.unsqueeze(0).transpose(1, 2).contiguous()
        v = v.unsqueeze(0).transpose(1, 2).contiguous()
        out = guided_sage(q, k, v, scheduler.guide_bias, scheduler.guide_queries, self.active_topk, self.BLKQ, self.BLKK, self.arch)
        return out.transpose(1, 2).reshape(max_seqlen_q, -1)

    DynamicSparseAttnWeight.apply_sage2 = apply
