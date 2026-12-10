"""Request-level conditioner substage timing; no tensors or weights are changed."""

import functools
import time


def install():
    import torch
    from loguru import logger

    from lightx2v.models.input_encoders.hf.minimax_h3.qwen3vl import MiniMaxH3Qwen3VLTextEncoder, _Qwen3VLTextBackboneWeights
    from lightx2v.models.input_encoders.hf.minimax_h3.qwen3vl_vision import MiniMaxH3Qwen3VLVisionTower, _PatchEmbed

    def instrument(cls, method, label):
        original = getattr(cls, method)

        @functools.wraps(original)
        def wrapped(*args, **kwargs):
            torch.cuda.synchronize()
            start = time.perf_counter()
            value = original(*args, **kwargs)
            torch.cuda.synchronize()
            logger.info("[Profile] Rank 0 - Level2_Log {} cost {:.6f} seconds", label, time.perf_counter() - start)
            return value

        setattr(cls, method, wrapped)

    instrument(MiniMaxH3Qwen3VLTextEncoder, "_prepare_keyframe_inputs", "Conditioner pixel preprocessing")
    instrument(MiniMaxH3Qwen3VLTextEncoder, "_encode_vision", "Conditioner vision including transfers")
    instrument(_Qwen3VLTextBackboneWeights, "forward", "Conditioner text backbone")
    instrument(MiniMaxH3Qwen3VLVisionTower, "forward", "Conditioner vision forward")
    instrument(MiniMaxH3Qwen3VLVisionTower, "to", "Conditioner vision migration")
    instrument(_PatchEmbed, "forward", "Conditioner patch embedding")
