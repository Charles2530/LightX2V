"""Compatibility shim for the installed Transformers/Qwen3-VL pair."""

from transformers.models.qwen3_vl.processing_qwen3_vl import Qwen3VLProcessor

if not hasattr(Qwen3VLProcessor, "create_mm_token_type_ids"):

    def _create_mm_token_type_ids(self, batch_input_ids):
        image_id = getattr(self, "image_token_id", self.tokenizer.convert_tokens_to_ids(self.image_token))
        video_id = getattr(self, "video_token_id", self.tokenizer.convert_tokens_to_ids(self.video_token))
        return [[1 if token_id == image_id else 2 if token_id == video_id else 0 for token_id in ids] for ids in batch_input_ids]

    Qwen3VLProcessor.create_mm_token_type_ids = _create_mm_token_type_ids
