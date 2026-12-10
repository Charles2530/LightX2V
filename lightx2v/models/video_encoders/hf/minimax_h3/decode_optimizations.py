"""Opt-in FP8 core-block projections for the currently loaded H3 decoder."""

import torch


def quantize_decoder_blocks(vae):
    """Quantize core linears; retain input/output and normalization boundaries.

    A full-decoder FP8 experiment failed on the small input projection. This
    switch only uses the existing FP8-F16 backend on block projections, and
    must be applied after loading the selected decoder, before first warmup.
    It changes decoded values and must not be enabled as an equivalent default.
    """
    if vae.execution_device.type != "cuda" or vae.quant_scheme != "fp8-f16-accum":
        raise ValueError("cr_vae_fp8_blocks requires CUDA and video_vae_quant_scheme='fp8-f16-accum'")
    count = 0

    def replace_linears(parent):
        nonlocal count
        for name, child in list(parent.named_children()):
            if not isinstance(child, torch.nn.Linear):
                replace_linears(child)
                continue
            linear = vae._make_fp8_linear(child)
            weight = child.weight.detach().float()
            scale = weight.abs().amax(dim=1, keepdim=True).clamp_min(1e-8) / 14.0
            linear.weight = (weight / scale).to(torch.float8_e4m3fn)
            linear.weight_scale = scale
            linear.bias = child.bias.detach().clone() if child.bias is not None else None
            linear.enable_fp8_f16_accum(14.0)
            if linear.fp8_activation_qmax is None:
                raise RuntimeError("FP8-F16 decoder kernel unavailable; refusing an unmeasured backend fallback")
            setattr(parent, name, linear)
            count += 1

    for block in vae.decoder.transformer_blocks:
        replace_linears(block)
    return count
