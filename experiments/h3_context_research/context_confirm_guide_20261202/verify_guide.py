"""Numerically check real sparse mask, additive logit bias and beta0 correction."""

from common import WORK, write
from guide import sparse_correction

from runtime import torch


def main():
    torch.set_grad_enabled(False)
    torch.manual_seed(2026)
    q = torch.randn(1, 2, 384, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn_like(q)
    v = torch.randn_like(q)
    mask = torch.rand(1, 2, 3, 6, device="cuda") > 0.55
    mask[:, :, :, 0] = True
    b = torch.zeros(384, device="cuda")
    b[140:190] = 0.5
    query = torch.zeros(384, device="cuda", dtype=torch.int32)
    query[20:320] = 1
    delta = sparse_correction(q, k, v, mask, b, query)
    from lightx2v.common.ops.attn.utils.sparge_util import quantize_qk_blocks

    qi, qs = quantize_qk_blocks(q, None, 128)
    ki, ks = quantize_qk_blocks(k, k.mean(-2, keepdim=True), 64)
    qr = qi.float() * qs.repeat_interleave(128, -1)[..., None]
    kr = ki.float() * ks.repeat_interleave(64, -1)[..., None]
    logits = qr @ kr.transpose(-1, -2) / 128**0.5
    fullmask = mask.repeat_interleave(128, 2).repeat_interleave(64, 3)
    logits.masked_fill_(~fullmask, -float("inf"))
    exact = (logits + b[None, None, None, :] * query[None, None, :, None]).softmax(-1) @ v.float() - logits.softmax(-1) @ v.float()
    err = float((delta.float() - exact).abs().max())
    rms = float((delta.float() - exact).square().mean().sqrt())
    assert err < 0.015, (err, rms)
    zero = sparse_correction(q, k, v, mask, torch.zeros_like(b), query)
    assert torch.equal(zero, torch.zeros_like(zero))
    unchanged = float(delta[:, :, query == 0].abs().max())
    assert unchanged == 0
    write(
        WORK / "guide_numeric_validation.json",
        {
            "max_absolute_error": err,
            "rms_error": rms,
            "beta0_exact": True,
            "non_video_queries_unchanged": True,
            "mask": "same arbitrary block mask; no added edges",
            "reference": "exact FP32 masked softmax with native int8-dequantized QK",
            "pv_note": "delta uses BF16 PV/FP32 accumulation; native base still Sage2 FP8 PV",
            "repository_changes": False,
        },
    )
    print("GUIDE_VERIFIED", err, rms, flush=True)


if __name__ == "__main__":
    main()
"""CUDA_VISIBLE_DEVICES=1 /mnt/afs_1/charles/codes/5090/LightX2V-main/.venv_h3_runtime/bin/python /mnt/afs_1/charles/experiments/context_confirm_guide_20261202/verify_guide.py"""
