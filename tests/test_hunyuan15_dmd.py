"""DMD adapter parity against the upstream differentiable transformer contract."""

import os
import unittest

import torch
from diffusers import HunyuanVideo15Transformer3DModel

from lightx2v_train.model_capabilities import DistributionMatchingCapability
from lightx2v_train.model_zoo.hunyuan_video.hunyuan_video_15 import HunyuanVideo15Model


class TestHunyuan15Dmd(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(17)
        self.model = HunyuanVideo15Model({"model": {"running_dtype": "fp32"}})
        self.model.device = torch.device("cuda" if os.environ.get("TEST_CUDA") else "cpu")
        self.model.vae_config = {"latent_channels": 4}
        self.model.transformer = HunyuanVideo15Transformer3DModel(
            in_channels=9,
            out_channels=4,
            num_attention_heads=1,
            attention_head_dim=16,
            num_layers=1,
            num_refiner_layers=1,
            text_embed_dim=16,
            text_embed_2_dim=8,
            image_embed_dim=8,
            rope_axes_dim=(4, 6, 6),
            task_type="t2v",
        ).to(self.model.device)
        self.x = torch.randn(1, 4, 2, 2, 2, device=self.model.device)
        self.sigma = torch.tensor([0.73123], device=self.model.device)
        self.condition = {
            "encoder_hidden_states": torch.randn(1, 3, 16, device=self.model.device),
            "encoder_attention_mask": torch.tensor([[1, 1, 0]], device=self.model.device),
            "encoder_hidden_states_2": torch.randn(1, 2, 8, device=self.model.device),
            "encoder_attention_mask_2": torch.tensor([[0, 0]], device=self.model.device),
        }

    def test_upstream_output_and_gradient(self):
        packed = torch.cat((self.x, torch.zeros_like(self.x), torch.zeros_like(self.x[:, :1])), dim=1)
        reference = self.model.transformer(hidden_states=packed, timestep=self.sigma * 1000, image_embeds=self.x.new_zeros(1, 729, 8), return_dict=False, **self.condition)[0]
        reference.square().mean().backward()
        expected = self.model.transformer.transformer_blocks[0].attn.to_q.weight.grad.clone()
        self.model.transformer.zero_grad(set_to_none=True)
        actual = self.model.predict_denoiser_output(self.x, self.sigma, self.condition)
        torch.testing.assert_close(actual, reference, atol=0, rtol=0)
        actual.square().mean().backward()
        torch.testing.assert_close(self.model.transformer.transformer_blocks[0].attn.to_q.weight.grad, expected, atol=0, rtol=0)
        self.assertGreater(float(expected.norm()), 0)

    def test_checkpoint_recomputation(self):
        direct = self.model.predict_denoiser_output(self.x, self.sigma, self.condition)
        direct.square().mean().backward()
        expected = {n: p.grad.clone() for n, p in self.model.transformer.named_parameters() if p.grad is not None}
        self.model.transformer.zero_grad(set_to_none=True)
        self.model.transformer.enable_gradient_checkpointing()
        recomputed = self.model.predict_denoiser_output(self.x, self.sigma, self.condition)
        recomputed.square().mean().backward()
        torch.testing.assert_close(recomputed, direct, atol=0, rtol=0)
        for name, parameter in self.model.transformer.named_parameters():
            if name in expected:
                torch.testing.assert_close(parameter.grad, expected[name], atol=0, rtol=0)

    def test_video_geometry_and_velocity(self):
        self.model.vae_scale_factor_temporal = 4
        self.model.vae_scale_factor_spatial = 16
        capability = self.model.ensure_capabilities().require(DistributionMatchingCapability)
        shape = capability.latent_shape({"conditioning": {"prompt": "test"}}, [{"value": [17, 256, 448]}], lambda v: v)
        self.assertEqual(shape, (1, 4, 5, 16, 28))
        velocity = torch.randn_like(self.x)
        torch.testing.assert_close(capability.x0_from_velocity(self.x, velocity, self.sigma), self.x - self.sigma.reshape(1, 1, 1, 1, 1) * velocity)
        self.assertEqual(capability.prepare_cached_condition(self.condition)["encoder_attention_mask"].dtype, torch.bool)

    def test_full_trainable_excludes_disconnected_text_outputs(self):
        self.model.set_full_trainable()
        self.model.predict_denoiser_output(self.x, self.sigma, self.condition).square().mean().backward()
        for name, parameter in self.model.transformer.named_parameters():
            if parameter.requires_grad:
                self.assertIsNotNone(parameter.grad, name)
        final = self.model.transformer.transformer_blocks[-1]
        self.assertFalse(final.attn.to_add_out.weight.requires_grad)
        self.assertTrue(all(not p.requires_grad for p in final.ff_context.parameters()))

    def test_exported_bf16_operand_matches_autocast_linear(self):
        # Modulation may hand a Linear FP32 activations. Its actual autocast
        # GEMM operands are BF16, which is the precision exported by capture.
        layer = torch.nn.Linear(32, 16).to(device=self.model.device, dtype=torch.bfloat16)
        x = torch.randn(64, 32, device=self.model.device, dtype=torch.float32)
        with torch.autocast(self.model.device.type, dtype=torch.bfloat16):
            expected = layer(x)
        actual = layer(x.bfloat16())
        torch.testing.assert_close(actual, expected, atol=0, rtol=0)


if __name__ == "__main__":
    torch.set_num_threads(2)
    unittest.main()

"""PYTHONPATH=.:lightx2v_train .venv/bin/python -m pytest tests/test_hunyuan15_dmd.py"""
