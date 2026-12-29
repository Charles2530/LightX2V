"""LightX2V QAT entry points; the numerical implementation is shared with LLMs."""
from fake_quant_ops.quant.qat import (
    QUANTIZER_REGISTER, INT4FakeQuantizer, NVFP4FakeQuantizer,
    MXFP4FakeQuantizer, MXFP4AutoFakeQuantizer, QATLinear,
    _BackwardQuantizedLinear, _quantize_k, normalize_quant_config,
    replace_blocks_linear, set_quantization_step, quantization_call,
)


def checkpoint_quantization(quant):
    """MXFP4 checkpoints saved before backend selection always used fake QDQ."""
    if quant and quant.get("format") == "mxfp4" and "backend" not in quant:
        return {**quant, "backend": "fake"}
    return quant


def validate_training_quantization(config):
    quant = normalize_quant_config(config.get("quant"))
    if quant is not None:
        model, training = config.get("model", {}), config.get("training", {})
        allowed = {"wan_t2v", "wan_t2v_14b", "minimax_h3_fl2av"}
        if "cache_build" in config or training.get("method") != "dmd" or model.get("name") not in allowed or model.get("causal", False):
            raise ValueError("QAT supports only ordinary Wan/MiniMax-H3 DMD; phased and autoregressive DMD are not supported.")
        if training.get("student", {}).get("train_type") != "full":
            raise ValueError("QAT requires training.student.train_type=full; LoRA is not supported.")
    return quant
