"""Validate native H3 LightVAE decoder mapping against official code."""

import json
import sys
from pathlib import Path

import torch

EXP = Path("/mnt/afs_1/charles/experiments/minimax_h3")
sys.path.insert(0, str(EXP / "research_20261021/LightVAE"))
from h3_lightvae_patch import make_decoder
from lightvae.h3_lightvae_decoder import Decoder


def main():
    ckpt = Path("/mnt/afs_1/charles/models/LightVAE/lightvae-lite-h3-decoder.safetensors")
    native, post, architecture, stats = make_decoder(ckpt, attn_type="torch_sdpa", use_compile=False, infer_dtype=torch.float32, sensitive_dtype=torch.float32)
    native = native.cuda()
    post = post.cuda()
    official = Decoder(checkpoint=str(ckpt)).eval().requires_grad_(False).cuda()
    torch.manual_seed(101)
    x = torch.randn(1, 24, 2, 4, 4, device="cuda", dtype=torch.float32)
    with torch.inference_mode():
        actual = native(post(x))
        expected = official.decoder(official.post_quant_conv(x))
    relative_l2 = ((actual - expected).norm() / expected.norm()).item()
    maximum = (actual - expected).abs().max().item()
    result = {
        "status": "pass" if relative_l2 < 1e-4 else "failed",
        "shape": list(x.shape),
        "relative_l2": relative_l2,
        "max_abs": maximum,
        "finite": bool(torch.isfinite(actual).all()),
        "native_dtype": "float32",
        "official_dtype": "float32",
        "attention": "torch_sdpa",
        "scope": "Raw decoder/post_quant_conv small-shape architecture mapping; not video quality. Full runs retain native mixed FP16/FP32 + Sage2 policy.",
        "official_source_commit": "38b0587d47df9188e3e05973265352962b20ada4",
    }
    path = EXP / "research_20261021/lightvae_mapping_check.json"
    path.write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result), flush=True)
    assert result["finite"] and result["status"] == "pass", result


if __name__ == "__main__":
    main()
