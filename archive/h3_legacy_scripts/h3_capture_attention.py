"""Capture four real H3 attention heads once, during excluded warmup only."""

import json
from pathlib import Path


def install(output_dir):
    import torch

    from lightx2v.common.ops.attn.dynamic_sparse_attn import DynamicSparseAttnWeight

    out = Path(output_dir)
    out.mkdir(parents=True, exist_ok=True)
    target = out / "h3_step1_block0_heads.pt"
    if target.exists():
        return
    original = DynamicSparseAttnWeight.apply_sage2
    state = {"captured": False}

    def wrapped(self, q, k, v, *args, **kwargs):
        if not state["captured"] and q.shape[0] > 100000:
            state["captured"] = True
            heads = sorted({0, q.shape[1] // 3, 2 * q.shape[1] // 3, q.shape[1] - 1})
            tensors = {name: tensor[:, heads, :].permute(1, 0, 2).unsqueeze(0).contiguous().cpu() for name, tensor in [("q", q), ("k", k), ("v", v)]}
            torch.save(tensors, target.with_suffix(".partial"))
            target.with_suffix(".partial").replace(target)
            (out / "capture.json").write_text(
                json.dumps(
                    {
                        "source_variant": "dit_eager",
                        "phase": "full_shape_warmup",
                        "seed": 42,
                        "head_indices": heads,
                        "original_shape_lhd": list(q.shape),
                        "saved_shape_bhld": list(tensors["q"].shape),
                        "dtype": str(q.dtype),
                        "note": "First full-size sparse attention invocation. Capture time is excluded from measured requests. Not included in downloadable sample ZIP.",
                    },
                    indent=2,
                )
                + "\n"
            )
            print("CAPTURED_H3_QKV " + str(target), flush=True)
        return original(self, q, k, v, *args, **kwargs)

    DynamicSparseAttnWeight.apply_sage2 = wrapped
